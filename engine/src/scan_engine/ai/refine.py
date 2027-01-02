"""Corrects the head in passes: Claude says what looks wrong, measurements decide how much, and every change
has to prove itself.

A pass goes like this. Claude sees each photo next to the model and proposes changes. For each one the
photos are asked how far it should go. Together they are applied and measured again; what makes a region
worse is dropped. Then Claude compares before and after without knowing which is which. Only if the result is
better does the pass stay.

A pass can also be about a single place that the user marked with the pencil. Claude then sees only this
place, in the photos that show it, and nothing outside it can move.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np
from numpy.typing import NDArray

from ..api.schemas import (
    Difference,
    FaceRegion,
    Fix,
    Language,
    Outcome,
    Photo,
    RefinePass,
    RegionScore,
    Touch,
)
from ..api.schemas import Verdict as Better
from ..geometry.deform import (
    MOST_BY_HAND_MM,
    MOST_IN_ALL_MM,
    PAIRED,
    SURFACE,
    DeformError,
    Edit,
    Field,
    Frame,
    Region,
    Side,
    Stroke,
    apply,
    field_of,
    most_of,
    retouch,
)
from ..geometry.deform import Change as Wanted
from ..geometry.mesh import Mesh, Vec
from ..vision.camera import Pose, look
from ..vision.match import REGIONS, Model, PhotoFit, Trace, remeasure
from ..vision.render import Renderer, shade_clay, shade_normals
from .claude import PRICES, AiError, Claude, most_for, picture_tokens, text_tokens
from .marked import Box, Marked, area_of, outline_in, unmoved
from .prompts import (
    COMPARE_TOKENS,
    MOST_FIXES,
    PLAN_TOKENS,
    AreaPlan,
    AreaProposal,
    Plan,
    Proposal,
    Verdict,
    compare_task,
    picture,
    plan_task,
    say,
)

LEAST_MM = 0.3  # smaller changes can't be seen
HINT_MM = {"high": 1.0, "medium": 1.5, "low": 2.5}  # how far off Claude's amounts may be
USUAL_MM = 1.5  # the scan is rarely further off than this
MARKED_MM = 3.0  # but it is where the user says so
DOUBT = 1.0  # how many times their uncertainty the photos have to contradict a change, to rule it out
MARKED_DOUBT = 2.0  # more where the user says so, since one in six does by chance. Claude compares anyway.
WORSE = 1.0  # the errors may not grow by more than this
SIDE_EFFECT = 2.0  # except next to a correction that gains at least five times as much
MOST_PHOTOS = 5  # four pictures each, and 20 are the limit
PICTURE_PX = 784  # longest side; a multiple of 28, which is what counts for the price
USUAL_PLAN, USUAL_COMPARE = 5000, 1800  # tokens in a typical answer
WHOLE: dict[str, str] = {"nose_bridge": "nose", "nose_tip": "nose", "nostrils": "nose"}
ANGLES = {
    "front": "from the front",
    "left_three_quarter": "three-quarter view of the person's left side",
    "right_three_quarter": "three-quarter view of the person's right side",
    "left_profile": "profile of the person's left side",
    "right_profile": "profile of the person's right side",
    "back": "from behind",
}


@dataclass(slots=True)
class Seen:
    """A photo that takes part, with what was measured in it."""

    photo: Photo
    rgb: NDArray[np.uint8]
    fit: PhotoFit
    before: list[Difference]  # as first matched; the uncertainties come from here


@dataclass(slots=True)
class State:
    """The model with a set of changes applied."""

    mesh: Mesh
    model: Model
    found: list[list[Difference]]  # for each photo
    traces: list[dict[FaceRegion, Trace]]


@dataclass(slots=True)
class Head:
    """The merged model before any change."""

    mesh: Mesh
    model: Model
    frame: Frame
    crosses: Callable[[Mesh], bool]
    touches: list[Touch] = field(default_factory=list)  # what the user did by hand, on top of everything


def edit_of(fix: Fix) -> Edit:
    return Edit(
        region=fix.region,
        change=fix.change,
        side=fix.side,
        reach=fix.reach,
        mm=fix.mm if fix.user_mm is None else fix.user_mm,
        points=np.array(fix.points) if fix.points else None,
        moves=np.array(fix.moves) if fix.moves else None,
        radius=fix.radius,
        area=area_of(fix.area) if fix.area else None,
    )


def shaped(head: Head, fixes: list[Fix]) -> Mesh:
    edits = [edit_of(f) for f in fixes if f.on]
    vertices = apply(head.frame, edits, head.mesh.vertices, head.mesh.faces)
    for t in head.touches:
        if t.on:
            vertices = retouch(vertices, head.mesh.faces, stroke_of(t))
    return Mesh(vertices, head.mesh.faces)


def stroke_of(touch: Touch) -> Stroke:
    ways = None
    if touch.tool != "smooth":
        ways = np.array(touch.ways, float)
        ways /= np.maximum(np.linalg.norm(ways, axis=1, keepdims=True), 1.0)
    return Stroke(np.array(touch.points, float), ways, touch.radius, touch.amount)


def state_of(head: Head, mesh: Mesh, photos: list[Seen]) -> State:
    model = Model(Renderer(mesh), head.model.landmarks, head.model.head, head.model.neck)
    traces: list[dict[FaceRegion, Trace]] = [{} for _ in photos]
    found = [remeasure(model, p.fit, p.before, t) for p, t in zip(photos, traces, strict=True)]
    return State(mesh, model, found, traces)


def errors(found: list[list[Difference]]) -> dict[str, float]:
    """How far each region is off, as the sum of squares in units of the uncertainty. What lies within the
    uncertainty is no error, and expression doesn't count."""
    out: dict[str, float] = {}
    for differences in found:
        for d in differences:
            if not d.expression:
                off = sum(max(0.0, abs(m.mm) / m.unsure_mm - 1) ** 2 for m in d.measures)
                out[d.region] = out.get(d.region, 0.0) + off
    return out


# ---- pictures ------------------------------------------------------------------------------------


def size_of(box: tuple[float, float, float, float]) -> tuple[int, int]:
    x0, y0, x1, y1 = box
    step = max(x1 - x0, y1 - y0) / PICTURE_PX
    return max(1, round((x1 - x0) / step)), max(1, round((y1 - y0) / step))


def _shown(seen: Seen, i: int, marked: Marked | None) -> tuple[Pose, Box]:
    """From where a photo is compared with the model, and which part of it."""
    if marked is None:
        return seen.fit.head.pose, seen.fit.evidence.head.crop
    return marked.views[i].pose, marked.views[i].crop


def _photo(seen: Seen, crop: Box) -> NDArray[np.uint8]:
    """A part of the photo, and nothing of the room or of other people."""
    from PIL import Image
    from scipy.ndimage import binary_dilation, gaussian_filter

    x0, y0, x1, y1 = crop
    room = max(2, round(0.008 * (y1 - y0)))
    person = binary_dilation(seen.fit.evidence.person[y0:y1, x0:x1], iterations=room)
    share = gaussian_filter(person.astype(np.float32), room / 2)[..., None]
    cut = seen.rgb[y0:y1, x0:x1] * share + 128 * (1 - share)
    return np.array(Image.fromarray(cut.astype(np.uint8)).resize(size_of(crop), Image.Resampling.LANCZOS))


@dataclass(slots=True)
class Pictures:
    photo: NDArray[np.uint8]
    clay: NDArray[np.uint8]
    normals: NDArray[np.uint8]
    overlay: NDArray[np.uint8]


def _pictures(seen: Seen, state: State, i: int, marked: Marked | None) -> Pictures:
    from scipy.ndimage import binary_dilation, binary_erosion

    pose, crop = _shown(seen, i, marked)
    photo = _photo(seen, crop)
    view = look(state.model.rays, pose, crop, PICTURE_PX)
    h, w = photo.shape[:2]
    inside = view.hit.mask[:h, :w]
    line = binary_dilation(inside & ~binary_erosion(inside, border_value=1))
    overlay = photo.copy()
    overlay[: line.shape[0], : line.shape[1]][line] = (255, 40, 30)
    out = Pictures(
        photo, shade_clay(view.hit, view.camera, 128), shade_normals(view.hit, view.camera), overlay
    )
    if marked is not None:
        around = marked.line(view, state.mesh.faces)
        for rgb in (out.photo, out.clay, out.normals, out.overlay):
            here = around[: rgb.shape[0], : rgb.shape[1]]
            rgb[: here.shape[0], : here.shape[1]][here] = (255, 215, 0)
    return out


def _measured(found: list[Difference]) -> str:
    names = {
        "right": "photo further to the right of the picture by",
        "up": "photo further up by",
        "wider": "wider in the photo by",
        "taller": "taller in the photo by",
        "outline": "photo's outline further out by",
    }
    lines = [
        f"- {d.region}: "
        + ", ".join(f"{names[m.kind]} {m.mm:+.1f} (± {m.unsure_mm:.1f})" for m in d.measures)
        for d in found
        if not d.expression
    ]
    return "\n".join(lines) or "- nothing could be measured in this view"


def plan_question(
    photos: list[Seen], state: State, history: list[RefinePass], marked: Marked | None = None
) -> list[dict]:  # type: ignore[type-arg]
    out, n = [], 0
    for i, seen in enumerate(photos):
        p = _pictures(seen, state, i, marked)
        out.append(say(f"View {i + 1}: {ANGLES[seen.photo.tags.angle]}."))
        for name, rgb in (
            ("photo", p.photo),
            ("scan", p.clay),
            ("outline of the scan on the photo", p.overlay),
            ("surface directions of the scan", p.normals),
        ):
            n += 1
            out += [say(f"Image {n}, view {i + 1}, {name}:"), picture(rgb)]
        if marked is None:
            out.append(say(f"Measured in view {i + 1}, in mm:\n{_measured(state.found[i])}"))
    done = [
        f"- {'marked place' if f.area else f.region} {f.change} {edit_of(f).mm:.1f} mm: {_became(f)}"
        for p in history[-3:]
        for f in p.fixes
        if marked is None or f.area == marked.area
    ]
    if done:
        out.append(say("Tried before. The renders above already include what was kept:\n" + "\n".join(done)))
    if marked is None:
        ask = "Which parts of the scan have a shape that differs from the photos? Give scores and fixes."
    else:
        ask = "How should the shape of the marked place change? Give a score and fixes."
        if marked.wish:
            out.append(say(f"The user wrote about the marked place: {json.dumps(marked.wish)}"))
    out.append(say(ask))
    return out


def _became(fix: Fix) -> str:
    if fix.on == (fix.outcome == "kept"):
        return OUTCOMES[fix.outcome]
    return "the user wants this one" if fix.on else "the user doesn't want this one"


OUTCOMES = {
    "kept": "kept",
    "too_small": "too small to matter",
    "contradicted": "the measurements say the opposite",
    "worse": "made the measurements worse",
    "not_better": "undone, no visible improvement",
    "impossible": "can't be done",
    "unchecked": "not checked, so left out",
    "too_far": "would have changed the scan too much",
}


def compare_question(photos: list[Seen], a: State, b: State, marked: Marked | None = None) -> list[dict]:  # type: ignore[type-arg]
    out, n = [], 0
    for i, seen in enumerate(photos):
        first, second = (_pictures(seen, s, i, marked) for s in (a, b))
        out.append(say(f"View {i + 1}: {ANGLES[seen.photo.tags.angle]}."))
        versions = [("photo", first.photo), ("version A", first.clay), ("version B", second.clay)]
        for name, rgb in versions:
            n += 1
            out += [say(f"Image {n}, view {i + 1}, {name}:"), picture(rgb)]
    out.append(say("Which version is closer to the person in the photos?"))
    return out


# ---- cost ----------------------------------------------------------------------------------------


def cost(photos: list[Photo], model: str, passes: int, fallback: bool) -> tuple[float, float]:
    """What a run usually costs in US dollars, and the most it can."""
    sizes = [size_of(p.match.head_box) for p in photos if p.match]
    return _cost(sizes, model, passes, fallback, False)


def cost_marked(views: int, model: str, fallback: bool) -> tuple[float, float]:
    """The same for a place that the user marked, with that many photos."""
    return _cost([(PICTURE_PX, PICTURE_PX)] * views, model, 1, fallback, True)


def _cost(
    sizes: list[tuple[int, int]], model: str, passes: int, fallback: bool, marked: bool
) -> tuple[float, float]:
    pixels = sum(picture_tokens(*size) for size in sizes)
    plan = 4 * pixels + 900 * len(sizes) + 1800 + text_tokens(plan_task("pl", marked)) + 1500
    compare = 3 * pixels + 60 * len(sizes) + 40 + text_tokens(compare_task("pl", marked)) + 1500
    price = PRICES[model]
    usual = price.of(plan, USUAL_PLAN) + price.of(compare, USUAL_COMPARE)
    most = most_for(model, plan, PLAN_TOKENS, fallback) + most_for(model, compare, COMPARE_TOKENS, fallback)
    return passes * usual, passes * most


def taking_part(photos: list[Photo], revision: str) -> list[Photo]:
    """The best matched photos, at most one for each angle before any angle comes twice."""
    good = [p for p in usable(photos, revision) if p.match and p.match.differences]
    good.sort(key=lambda p: -p.match.px_per_mm if p.match else 0)
    nth = {p.id: sum(q.tags.angle == p.tags.angle for q in good[:i]) for i, p in enumerate(good)}
    return sorted(good, key=lambda p: nth[p.id])[:MOST_PHOTOS]


def usable(photos: list[Photo], revision: str) -> list[Photo]:
    """Photos whose match is good and up to date."""
    good = [p for p in photos if p.match and p.match.merged_revision == revision and p.match.sure]
    return [p for p in good if p.match and p.match.angle == p.tags.angle]


# ---- amounts -------------------------------------------------------------------------------------


@dataclass(slots=True)
class Idea:
    """What Claude proposes, for the face or for a marked place."""

    region: Region
    change: Wanted
    side: Side
    said: Proposal | AreaProposal


def _idea(p: Proposal | AreaProposal) -> Idea:
    if isinstance(p, AreaProposal):
        spot = p.where == "spot" and p.change not in ("even", "match_outline")
        return Idea("spot" if spot else "area", p.change, "both", p)
    return Idea(p.region, p.change, p.side if p.region in PAIRED else "both", p)


@dataclass(slots=True)
class _Pass:
    head: Head
    photos: list[Seen]
    state: State
    marked: Marked | None = None
    # What the changes accepted so far should do to the measurements, by photo and region.
    foreseen: dict[tuple[int, str], Vec] = field(default_factory=dict)

    def rows(self) -> list[tuple[int, FaceRegion, Vec, Vec]]:
        """Differences and uncertainties, as they should be after the changes accepted so far."""
        out = []
        for i, found in enumerate(self.state.found):
            for d in found:
                if d.expression:
                    continue
                mm, unsure = np.zeros(5), np.full(5, np.inf)
                for m in d.measures:
                    k = ("right", "up", "wider", "taller", "outline").index(m.kind)
                    mm[k], unsure[k] = m.mm, m.unsure_mm
                if d.region in self.state.traces[i]:
                    out.append((i, d.region, mm + self.foreseen.get((i, d.region), 0.0), unsure))
        return out

    def _effect(self, i: int, region: FaceRegion, shape: Field, mm: float) -> Vec:
        trace, pose = self.state.traces[i][region], self.photos[i].fit.head.pose
        return trace.effect(pose, self.head.model.landmarks, lambda p: shape.displace(p, mm) - p)

    def _accept(self, shape: Field, mm: float) -> None:
        for i, traces in enumerate(self.state.traces):
            for region in traces:
                now = self.foreseen.get((i, region), np.zeros(5))
                self.foreseen[i, region] = now + self._effect(i, region, shape, mm)

    def evidence(self, shape: Field) -> tuple[float, float]:
        """The amount in mm that fits the photos best, and how much they know about it (1 / variance)."""
        pull = known = 0.0
        for i, region, mm, unsure in self.rows():
            per_mm = self._effect(i, region, shape, 1.0)
            per_mm[np.abs(per_mm) < 0.05] = 0
            pull -= float((mm * per_mm / unsure**2).sum())
            known += float((per_mm**2 / unsure**2).sum())
        return (pull / known if known > 0 else 0.0), known

    def edit_from(self, idea: Idea) -> tuple[Edit, float]:
        """The change that is meant, and the amount Claude has in mind."""
        p = idea.said
        edit = Edit(idea.region, idea.change, idea.side, p.reach)
        if self.marked is not None:
            edit.area = area_of(self.marked.area)
        most = most_of(edit)
        hint = float(np.clip(p.mm if np.isfinite(p.mm) else 1.0, 0.5, most))
        if not 1 <= p.view <= len(self.photos):
            raise DeformError("There is no such view")
        i = p.view - 1
        if idea.region == "spot":
            edit.points = self._spot(i, p)[None]
            edit.radius = {"tight": 8.0, "normal": 13.0, "wide": 20.0}[p.reach]
        if idea.change == "match_outline":
            edge, moves = self._outline(i, idea.region)
            every = max(1, len(edge) // 40)
            edit.points, edit.moves = edge[::every], moves[::every]
            hint = float(np.clip(np.linalg.norm(edit.moves, axis=1).max(), 0.0, most))
        return edit, hint

    def _outline(self, i: int, region: str) -> tuple[Vec, Vec]:
        if self.marked is None:
            where = {str(k): t for k, t in self.state.traces[i].items()}
            trace = where.get(WHOLE.get(region, region))
            edge, moves = (trace.edge, trace.off[:, None] * trace.out) if trace else (np.zeros((0, 3)),) * 2
        else:
            rays, mesh = self.state.model.rays, self.state.mesh
            edge, moves = outline_in(self.photos[i], self.marked.views[i], rays, mesh, self.marked.inside)
            edge = unmoved(self.head.mesh, mesh, edge) if len(edge) else edge
        if len(edge) < 8:
            raise DeformError("The outline of this region can't be seen in this view")
        return edge, moves

    def _spot(self, i: int, p: Proposal | AreaProposal) -> Vec:
        if p.spot is None:
            raise DeformError("A spot needs a place")
        pose, (x0, y0, x1, y1) = _shown(self.photos[i], i, self.marked)
        view = look(self.state.model.rays, pose, (x0, y0, x1, y1))
        share = np.array([p.spot.x_percent, p.spot.y_percent]) / 100
        at = view.surface(np.array([[x0, y0]]) + share * [x1 - x0, y1 - y0])[0]
        if self.marked is not None:
            marked = self.state.mesh.vertices[self.marked.inside]
            if not np.isfinite(at[0]) or np.linalg.norm(marked - at, axis=1).min() > 6:
                raise DeformError("This place is not marked")
            return unmoved(self.head.mesh, self.state.mesh, at[None])[0]
        known = self.head.model.landmarks
        if not np.isfinite(at[0]) or np.nanmin(np.linalg.norm(known - at, axis=1)) > 25:
            raise DeformError("This place is not on the face")
        return at

    def judge(self, p: Proposal | AreaProposal) -> Fix:
        """Turns a proposal into a change with an amount, or says why not."""
        idea = _idea(p)
        i = p.view - 1
        fix = Fix(
            id="",
            region=idea.region,
            change=idea.change,
            side=idea.side,
            reach=p.reach,
            photo=self.photos[i].photo.id if 0 <= i < len(self.photos) else None,
            confidence=p.confidence,
            reason=" ".join(p.reason.split())[:300],
            asked_mm=round(float(np.clip(np.nan_to_num(p.mm), 0, 99)), 1),
            mm=0.0,
            on=False,
            outcome="impossible",
            measured=False,
            area=self.marked.area if self.marked else None,
        )
        shape: Field | None = None
        try:
            edit, hint = self.edit_from(idea)
            # Kept even if it is left out, so that the user can still decide otherwise.
            if edit.points is not None:
                fix.points = [_triple(v) for v in edit.points]
                fix.radius = edit.radius
            if edit.moves is not None:
                fix.moves = [_triple(v) for v in edit.moves]
            most = most_of(edit)
            if edit.change in SURFACE:
                if edit.region not in ("seam", "spot", "area"):
                    field_of(self.head.frame, Edit(edit.region, "forward", edit.side))  # does it exist?
                elif edit.region == "seam" and edit.change == "sharpen":
                    return fix
                mm = hint * {"high": 1.0, "medium": 0.75, "low": 0.5}[p.confidence]
                if edit.change == "even":
                    mm *= 1.5  # it has to reach the top of the lump
            else:
                shape = field_of(self.head.frame, edit)
                best, known = self.evidence(shape)
                if best * np.sqrt(known) < -(DOUBT if self.marked is None else MARKED_DOUBT):
                    fix.outcome = "contradicted"
                    return fix
                fix.measured = known > 0.25 and best > 0
                usual = USUAL_MM if self.marked is None else MARKED_MM
                trust = 1 / HINT_MM[p.confidence] ** 2
                mm = (hint * trust + best * known) / (trust + 1 / usual**2 + known)
                most = min(most, shape.most)
        except DeformError:
            return fix
        edit.mm = fix.mm = round(float(np.clip(mm, 0, most)), 2)
        if fix.mm < LEAST_MM:
            fix.outcome = "too_small"
            return fix
        fix.on, fix.outcome = True, "kept"
        if shape is not None:
            self._accept(shape, fix.mm)
        return fix


def _triple(v: Vec) -> tuple[float, float, float]:
    x, y, z = (round(float(c), 3) for c in v)
    return x, y, z


# ---- the loop ------------------------------------------------------------------------------------


def furthest(head: Head, mesh: Mesh) -> float:
    return float(np.linalg.norm(mesh.vertices - head.mesh.vertices, axis=1).max())


def _moves(head: Head, fixes: list[Fix]) -> set[str]:
    """The regions whose surface these changes shift. The detector reacts to the whole face, so elsewhere
    the measurements can change although nothing has."""
    edits = [edit_of(f) for f in fixes if f.change not in SURFACE]
    marks = head.model.landmarks
    known = np.isfinite(marks[:, 0])
    shift = np.zeros(len(marks))
    shift[known] = np.linalg.norm(
        apply(head.frame, edits, marks[known], head.mesh.faces) - marks[known], axis=1
    )
    return {region for region, numbers in REGIONS.items() if shift[numbers].max() > 0.1}


def _spoiled(grown: dict[str, float], fixes: list[Fix]) -> str | None:
    """The region that these changes make worse than is acceptable, if there is one. A wider jaw also moves
    the detector's points on the chin a little, which is no reason to give up a jaw that fits far better."""
    if not grown:
        return None
    gain = -sum(g for g in grown.values() if g < 0)
    aside = max(WORSE, min(SIDE_EFFECT, gain / 5))
    aimed = {WHOLE.get(f.region, f.region) for f in fixes}
    over = {region: g - (WORSE if region in aimed else aside) for region, g in grown.items()}
    if max(over.values()) <= 0 and sum(grown.values()) <= WORSE:
        return None
    return max(over, key=lambda region: over[region])


def _settle(
    head: Head, photos: list[Seen], start: State, earlier: list[Fix], fixes: list[Fix], marked: bool = False
) -> tuple[State, float] | None:
    """Applies the changes and takes back those that don't hold up. Returns the result and by how much the
    errors have grown (less than 0 is better), or None if nothing is left."""
    before = errors(start.found)
    # What the user did by hand may already go further than Claude is allowed to.
    most = max(MOST_BY_HAND_MM if marked else MOST_IN_ALL_MM, furthest(head, start.mesh))
    while any(f.on for f in fixes):
        mesh = shaped(head, earlier + fixes)
        active = [f for f in fixes if f.on]
        if furthest(head, mesh) > most or head.crosses(mesh):
            # Sharpening is the likeliest cause, then the largest change.
            worst = max(active, key=lambda f: (f.change in SURFACE, f.mm))
            worst.on, worst.outcome = False, "too_far"
            continue
        state = state_of(head, mesh, photos)
        after = errors(state.found)
        grown = {r: after.get(r, 0) - before.get(r, 0) for r in _moves(head, active)}
        region = _spoiled(grown, active)
        if region is None:
            return state, sum(grown.values())
        guilty = [f for f in active if region in _moves(head, [f])] or active
        for f in guilty[-1:]:  # the least certain one
            f.on, f.outcome = False, "worse"
    return None


def one_pass(
    head: Head,
    photos: list[Seen],
    state: State,
    history: list[RefinePass],
    claude: Claude,
    new_id: Callable[[], str],
    flip: bool,
    progress: Callable[[float, str], None],
    language: Language = "en",
    marked: Marked | None = None,
) -> tuple[RefinePass, State, str | None]:
    """The record of the pass, the model after it, and what went wrong if Claude couldn't finish it."""
    number = len(history) + 1
    earlier = [f for p in history for f in p.fixes]
    spent = claude.spent.dollars
    progress(0.0, "Claude is comparing the model with the photos")
    question = plan_question(photos, state, history, marked)
    asked: Plan | AreaPlan
    if marked is None:
        asked = claude.ask(plan_task(language), question, Plan, PLAN_TOKENS)
        said = [(str(s.region), s.score, s.note) for s in asked.scores]
    else:
        asked = claude.ask(plan_task(language, True), question, AreaPlan, PLAN_TOKENS)
        said = [("area", asked.score, asked.note)]
    progress(0.5, "Measuring how far each correction should go")
    work = _Pass(head, photos, state, marked)
    fixes = []
    for p in asked.fixes[:MOST_FIXES]:
        fix = work.judge(p)
        fix.id = new_id()
        fixes.append(fix)
    scores = {
        region: RegionScore(region=region, score=min(10, max(0, score)), note=" ".join(note.split())[:120])
        for region, score, note in said
    }
    done = RefinePass(
        number=number,
        model=claude.answered_by,
        scores=list(scores.values()),
        fixes=fixes,
        error_before=round(sum(errors(state.found).values()), 2),
        error_after=None,
        verdict=None,
        verdict_reason="",
        dollars=0.0,
        marked=marked is not None,
        wish=marked.wish if marked else "",
    )
    after: State | None = None
    settled = _settle(head, photos, state, earlier, fixes, marked is not None)
    if settled is not None:
        after, grown = settled
        done.error_after = round(max(0.0, done.error_before + grown), 2)
        progress(0.7, "Claude is comparing before and after")
        pair = (after, state) if flip else (state, after)
        try:
            question = compare_question(photos, *pair, marked)
            v = claude.ask(compare_task(language, marked is not None), question, Verdict, COMPARE_TOKENS)
        except AiError as e:
            _undo(fixes, "unchecked")
            done.dollars = claude.spent.dollars - spent
            return done, state, str(e)
        first: Better = "after" if flip else "before"
        second: Better = "before" if flip else "after"
        done.verdict = {"A": first, "B": second}.get(v.closer, "same")
        # The letters mean nothing to the user.
        done.verdict_reason = "" if done.verdict == "same" else _named(v.reason, first, second, language)
        gained = grown < -0.5
        if done.verdict == "before" or (done.verdict == "same" and not gained):
            _undo(fixes, "not_better")
            after = None
    done.dollars = claude.spent.dollars - spent
    return done, after or state, None


def _undo(fixes: list[Fix], why: Outcome) -> None:
    for f in fixes:
        if f.on:
            f.on, f.outcome = False, why


SIDES: dict[Language, dict[Better, str]] = {
    "en": {"before": '"before"', "after": '"after"'},
    "pl": {"before": "„przed”", "after": "„po”"},
}


def _named(reason: str, a: Better, b: Better, language: Language) -> str:
    import re

    text = " ".join(reason.split())[:400]
    names = {"A": SIDES[language][a], "B": SIDES[language][b]}
    return re.sub(r"\b[Vv]ersion ([AB])\b", lambda m: names[m[1]], text)
