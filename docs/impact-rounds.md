# The impact phase: touches and rounds

Contacts under the impact law fire in rounds, in the order in which they touch, each with the geometry at its touch. Firing every
contact that closes at the start of a substep together, at the penetrated geometry, would make the outcome depend on where the
substep's boundary falls inside the approach: a contact the ball reaches later would act as if simultaneous, and a curved surface's
normal would be taken at the penetrated depth. `tests/test_impact_touch.py` holds the outgoing velocity's spread over eight phases of
one substep within 0.01 of the incoming speed.

The math (core/soft/x14/touch14.h, host and device, any scalar; law14.h impact_phase is the CPU reference; the GPU and the reverse
follow it). At the substep's start (q, v), on the staged impact-law contacts (dist < margin = 0) of every active object (its floor contact,
its body contacts, its object-object contacts), with v_1 = v. One timeline is shared by every object: one path, one event per round.

Round k (k = 1, 2, ...) at velocity v_k:
1. Touch. Every staged contact gets a touch on the path's last segment (step 3): a crossing at s (kTouchFound), in contact at the
   segment's end (kTouchAt), or none. A first round (no event yet) searches back from the substep's start over s in [0, h]; a contact
   penetrating over that whole search touched before it, so it is in contact at every event inside it (kTouchAt). A later round
   searches forward from the last event t_prev (< 0) up to the substep's start only, s in [t_prev, 0] (delay -s); a contact touching at
   t_prev is in contact there (kTouchAt). A touch after the substep's start is the next substep's: once the positions move onto the
   event-driven path (step 7) that contact is not penetrating now, and the next substep finds its touch from the real state.
2. Closing, event, group.
   - Closing: a touch whose normal speed there, v_n,t (n from the ball to the other side), is below -impact[0]. The staged row does
     not decide: after an earlier round the staged geometry belongs to the pre-impulse path, and on a curved, moving surface the speed
     at the penetrated depth is not the speed at the touch. If none closes, the rounds end.
   - Event: a first round's is t_1 = -tau_max, tau_max the largest touch time of the closing crossings (0 if every closing contact is
     in contact over the whole search); a later round's is t_prev + delta, delta the smallest delay of the closing crossings (0 if a
     closing contact is in contact at t_prev). The crossing that sets it is the round's leader (none when the event is t_prev or the
     substep's start because of a contact in contact there).
   - Group: the closing contacts in contact at the event: a crossing whose lag behind it, |v_n,t| times the time between, is at most
     kTouchGap = 1e-6 m, and every closing kTouchAt contact. A contact may join a group again in a later round when it closes again (a
     wedge). kTouchGap is ten times the staged distance's largest float32 error at a body's scale (9.7e-8 m over 200,000 placements,
     tests/touch_gap_err.cpp). Selection is piecewise constant in (q, v): the reverse reads it from the record, never recomputes it.
3. Path and touch. The path inside the substep is piecewise: the state at the substep's start lies on the path at v_1, so the state
   goes back from the start to the first event along v_1, then forward from each event along the velocity after it (v_2 after round
   1's impulse, ...), the same segments for every object. A body contact's ball moves relative to the geom body at each segment's
   velocity, taken as a constant twist (x = the geom body's origin now, v_x its velocity and w its angular velocity from J(b, x) and the
   rotational Jacobian at the segment's v, v_c the ball's centre velocity):
       touch_centre(c, v_c, x, v_x, w, s) = x + Rot(w s) (c - x - (v_c - v_x) s)      s > 0 backward, s < 0 forward
   (Rot by Rodrigues, its series below |w s|^2 = 1e-8; to first order c - (v_c - v_body(c)) s). Over the last substep the integrator
   moved everything with the current velocities, so for a body moving rigidly the backward segment is the discrete motion itself: the
   touch times it gives equal the touches of the discrete motion (the last substep's update interpolated, bisection) to 5 digits. The
   turning body needs the twist: a head turning at 5 rad/s over 2 ms with a 0.15 m lever moves 1.5 mm (mm2 overhangs mm3's pole by
   3.71 mm).
   - A body contact (touch_find): the earlier segments applied to the ball's current centre c, then the last segment's recollided
     distance d(s) (collide14, the ball against the geom at its current pose) sampled at kTouchSamples = 4 points from the end outward;
     the first sample on the other side of 0 from the end brackets the touch nearest the end, found from the secant's guess by
     kTouchIters = 8 steps of Newton on d (slope -v_n,t, v_n,t = n_t . (v_x + w x (pos_t - x) - v_c); the reverse takes the exact d',
     below) kept inside the bracket (bisection when Newton leaves it). A chord of the ball's path through the geom between two samples,
     both outside, is missed: it lasts under a quarter of the segment, so its depth is under (|v| far / 4)^2 / (8 rho), rho the
     surface's smallest radius of curvature (30 um for 10 m/s over a substep and rho 0.1 m). Where the collider refuses the moved ball
     (sphere-ellipsoid with the ball's centre inside the ellipsoid) the point counts as penetrating: exact, since a centre inside is a
     penetration deeper than the radius. Only the touch's own geometry at a refused point (a later round's contact whose centre is
     inside at the last event) is not representable: the host asserts, the device holds the world.
   - The floor (touch_floor): a sphere against the plane, d(s) = d_end - (n . v_c) s, d_end the staged distance moved along n with the
     centre through the earlier segments; closed form.
   - An object pair (touch_pair): two spheres, d(s) = |dc - dv s| - (r_a + r_b), dc = c_b - c_a through the earlier segments, dv =
     v_b - v_a; the root nearest the end on the searched side by the stable quadratic (the roots q / a and c0 / q, q = b + sign(b)
     sqrt(b^2 - a c0)); the normal at the touch from a to b.
   A crossing with v_n,t >= 0 (a graze) is none.
4. Rows at touch. The frame from n_t (make_frame with a zero tangent, as staging); a body contact's body point p_b = pos_t (dist_t is
   about 0) and ball point p_o = c + r n_t (its lever from the current centre), J = frame . (J(body, p_b) - J(ball, p_o)); the floor's
   ball point c - r n; a pair's points c_a + r_a n_t and c_b - r_b n_t, J = frame . (J(b, p_b) - J(a, p_a)).
5. The round's impulse. The group, per object its floor contact, then its coupling contacts in staged order: A_k = J_k M^-1 J_k' (M at
   q, factored once), b_k = S J_k v_k (S: 1 + e on the normal rows), the projected Gauss-Seidel impulse p_k, dv_k = M^-1 J_k' p_k,
   v_{k+1} = v_k + dv_k.
6. Termination and the cap. The rounds end when nothing closes. Each round fires at least one contact, up to the record's slots
   kImpactFire = 20 (NFIRE). When a simultaneous group is larger than the free slots rem = kImpactFire - nfired, the round fires the
   rem contacts with the largest closing speed (-v_n,t, ties by staged index, kept in staged order for the solve and kImpId; if the
   original leader was dropped, the earliest crossing among the kept contacts becomes the round's leader). Once no free slots remain
   (rem == 0), any contacts still closing in the next round are counted (ncapped) and stay in the soft solve. A contact that fired and
   separates at the end (v_n,t >= 0 at its touch in the last round's search, or no touch there) leaves the substep's soft solve; one
   still approaching stays in it: slower than its impact speed (the soft law's regime; taking it out let a kicked ball, pressed back
   toward the floor by a third round, sink for the substep), or closing at the cap. Only a planted wedge or a partial-group leftover
   that still closes reaches ncapped in the tests.
7. Positions onto the event-driven path. Round k's impulse acted at its event, tau_k = -t_k before the substep's start, so by now it
   moved the state by dv_k tau_k. So the positions move by
       dq = sum over rounds k of tau_k dv_k = sum over fired contacts c of tau_c Z_c p_c,   Z_c = M^-1 J_c', tau_c its round's tau_k
   applied as the integrator applies h v with h = 1 (law14.h displace: a free joint's position and quaternion, a ball joint's
   quaternion, an uncoupled hinge's angle; each object's position and quaternion), only when some tau_k != 0. The coupling contacts
   are then staged again at the corrected q; a fired contact that separates is matched there by object, kind, the other geom or
   object, and slot, and leaves the soft solve. The GPU engine does the same in an impact substep only: kernel P and the body's
   contacts run again at the corrected q, and the objects are staged again there without a second impact phase; a substep with no
   tau_k != 0 runs as before, bit for bit. Without it the ball lags its true path by dv tau (a phase-dependent error of the same
   family), and a contact the true path never reaches keeps a penetration whose spring acts in the soft solve. A contact reached only
   on the corrected path (not staged at the substep's start) is the next substep's: this substep's soft solve meets it (it is staged
   again at the corrected q), and the next substep's impact phase fires it at its touch while it still closes faster than the impact
   speed.
8. The substep then takes the summed dv as before: the smooth forces and the body's own rows at the start velocity, the objects' rows
   and every integration at the velocity after the impacts, from the corrected positions.

Known residuals at h = 2 ms, each first order in h and tested as convergence over h = 2, 1 and 0.5 ms (the spread at 0.5 ms at most
0.36 x the spread at 2 ms, two halvings at 0.6, and falling at each step; a spread is the largest over 8 phases, too noisy for a bar
on one halving): the moving-head crease's impulse spreads about 1.3 % at 8 m/s (the body's response to an impulse starts at a
substep boundary); two-round crease shots at 20 m/s spread about 0.35 % in velocity and 0.5 % in impulse (inside one substep no soft
dynamics act between two rounds); a ball dropped on the floor bounces with the speed at the substep's start, faster than at the
touch by g tau (the path's segments have constant velocity), so its bounce velocity is off by (1 + e) g tau, at most 0.032 m/s
(0.47 % at 3 m/s), which its apex carries as v dv / g (1.5 % of the rise at 3 m/s). Not an impact residual but met beside one: an
overlap the soft law holds (two balls resting 0.3 mm into each other) outlasts an impact's substep where the pair separates slowly,
and its spring then pushes them apart by an amount set by how far the event-driven path separated them by the substep's start (4 %
of the outgoing velocity at 6 m/s when two such balls meet the head; tests/test_impact_timeline.py starts them touching).

A contact touching at the substep's start (dist = 0, so tau = 0) gets exactly the staged rows, and a world without an impact runs no
part of this phase. In a world with an impact the floor's and an object pair's impulses act at their event too, so a bounce on the
floor alone also moves the positions onto the event-driven path.

Record (the object block). The fired slots are NFIRE = kImpactFire = 20 and the object-body contacts per world NCO = 24 (a hand's 25
geoms on a ball fire 9 to 19 contacts at once; with fewer slots such a world is held). The impact record's words end at kOhRounds = kOhImp + kOhImpW,
which depends on the body's nv and the number of objects (750 for nv 37 and one object); kOhWords = (kOhRounds + 2 + 31) / 32 * 32, so
the two words below lie inside the recorded part for every build (a static_assert, at least 2 spare words at every nv and object count
the objects build takes: nv <= 64, so nv 23 and 37 today):
  kImpId[0..19]  the fired contacts in impulse order, round after round, and bit 30 set on the slot
                 whose touch set its round's event (the leader; bits 28-29 hold the object, KO <= 4).
  kImpP          their impulses, 3 per slot, round after round.
  kOhRounds      bits 0-19: round starts, bit f set when slot f begins a round (bit 0 set whenever something fired); bits 20-27: the
                 contacts left closing at the cap (0 unless capped, at most 255). Written every substep.
  kOhRounds + 1  the impulses' sweeps summed, for measurements, compiled in under a define no build of the package sets; otherwise 0.
  kRecQ0         a new block after the coupled solves' part: the impact phase's own inputs, the body's q [NQ] and every object's q
                 [7 KO] at the substep's start, before the position correction. Written for every world in the taped forward (every
                 word has one writer). The body record's qpos and POSE and the object inputs' q (kRecIn) hold the corrected positions
                 the substep's soft part ran from. The uncorrected q is stored, not rebuilt as q_corr - dq: the quaternion
                 integration makes that inexact, and the reverse must see exactly what the forward used.
  The touches, the events' times and the displacement dq are recomputed by the reverse from kRecQ0 and the record's v (the selection,
  the rounds and their leaders, is read).
  The run logs the capped count beside the held impacts.
  Size: one object takes 2,912 words (float32) per world and substep at 64 contacts and 255 rows, 2,944 at 128 and 511, for a body with
  37 velocities. No world's record can overflow: the stride is fixed at build time, so the tape's budget is the only ceiling.

The reverse (x14/impact_vjp14.h on the CPU reference, x14adj/impact14_adj.h on the device), a chain over the rounds, last round first:
  - Each round's impulse reverse is the existing math (the fixed point's implicit function theorem on A_k, b_k, its C_r, C_p), with
    dv_k's cotangent g_k = the cotangent of v_{k+1} (all later rounds' and the substep's), carried to v_k by the round's reverse and
    added to v_{k+1}'s, so v_k's cotangent = g_{k+1} + (round k's d dv_k / d v_k)' g_{k+1}.
  - The path is shared: its segments are (v_j, s_j), s_1 = tau_1 and s_j = -delta_j, each s_j the leader's touch of round j (constant
    0 without a leader), and the event times tau_k = tau_{k-1} + s_k (tau_1 = s_1). A contact's touch in round k depends on q and on
    every earlier segment (v_j and s_j, j < k) and on v_k: so dJ_k and the leader's s_k have v_1 ... v_k columns, each through
    v_j = v + dv_1 + ... + dv_{j-1}, and the earlier leaders' s_j.
  - A touch's derivative is the implicit function theorem on d(s) = 0, not the search: ds = -dd / d'(s). A body contact's d' is the
    exact derivative of the composed path, taken as a Dual through touch_centre and the recollision (collide14's sphere-ellipsoid
    carries its own implicit-function derivative), d'(s) = n_t . (w x (c_s - x) - Rot(w s) (v_c - v_x)); the forward's Newton step
    uses -v_n,t, which drops the Rot(w s) (harmless there: the bracket keeps the root exact), but in the reverse that is an O(|w| s)
    error, about 1 % at 5 rad/s over 2 ms. The floor's and a pair's touches are closed forms, differentiated directly. kTouchAt
    contacts and the samples are piecewise constant (s = 0).
  - The position correction dq = sum_k tau_k dv_k: given the cotangent r of the corrected q (in velocity coordinates: the substep's
    reverse gives the cotangent of the corrected positions; displace's own tangent maps it to dq's), it adds
      to dv_k:    tau_k r                         (into round k's impulse reverse, beside g_k)
      to tau_k:   dv_k' r                         (into the event chain above: tau_k's leaders' touches)
    and q's own cotangent passes through displace (identity on hinges, the quaternion integration's tangent on free and ball joints).
    The restaging is piecewise constant (which contacts the soft solve keeps), read from the record.
  - The selection (which contacts in which round, from the rounds' word and kImpId; each round's leader from kImpId's bit 30) is read
    from the record.
  - The reverse reads the substep-start q from kRecQ0 (dq and the touches are recomputed from it) and runs the substep's own reverse
    at the corrected q, as the forward ran it.
Gradcheck: the adjoint against central differences of the CPU reference (double) on the head pair, the angled capsule end cap, a
two-round crease shot (the held body moving fast into the ball), the position correction alone (a fired body contact with tau well inside
(0, h), the cotangent of the corrected q only), and a case on each side of a round boundary and of a group boundary, each at least
10 kTouchGap from it (a cliff in the gradient at a boundary is expected; a wrong sign is not).

Dependent contacts (impact_merge_tol, core/soft/x14/impact_merge14.h; off by default): several contacts of one body that touch the
ball in the same round (geoms of one bone) give frame rows that are dependent or nearly so: three contacts are nine rows on the six
dimensions of the two bodies' relative motion. A = J M^-1 J' is then singular or very ill conditioned. The impulses are not unique and
the projected Gauss-Seidel sweeps converge to one of them very slowly (thousands of sweeps, while dv = M^-1 J' p, the only thing the
physics takes, is nearly fixed), so a round can reach the sweep cap and hold its world. With impact_merge_tol f > 0 a round fires only
independent contacts:
  - the order: the contact whose touch sets the round's event first (the record keeps its leader), then the deepest (the distance
    between the body's point at the touch and the ball's point at the current centre), ties by the staged order;
  - a contact is kept if it is the first, or if the Schur complement of its 3 x 3 block of A given the kept rows has a trace of at
    least f times the trace of its own block; the elimination is right-looking on a copy of A, a row at a time, with a relative ridge on
    the pivot (1e-9 in float64, 1e-5 in float32) used only to refuse a pivot that is not above it: a row whose pivot is not above the
    ridge is dropped, any other row is eliminated by its exact pivot, so a float32 duplicate or a contact with a zero diagonal is
    decided like in float64 (fractions down to about 1e-6 are resolved in float32);
  - a dropped contact is not fired: it leaves the round's rows J, M^-1 J', A, b and the impulses. It also leaves the soft solve, once
    it separates, together with the kept contact that spans it (it is marked as fired for the solve, not for the impulse): left in
    the soft solve while its twin leaves, it would push the ball on alone, by most of the impact speed at a depth of a centimetre.
    If it still closes faster than the impact speed after the kept contacts' impulses, a later round takes it;
  - the reverse (x14/impact_vjp14.h) applies the same rule to the same A before it builds a round, so the kept set is the forward's;
    the device reverse reads the fired record, which holds the kept contacts only. The restaging pass takes the separating dropped
    body contacts from the scratch (one slot per staged contact, so none can be lost).
The kept system is an ordinary impact with fewer contacts. The choice of which contacts are kept carries no gradient and is piecewise
constant, like fired or not fired; where a contact is dropped that is not exactly dependent, the impulse changes by what its rows add
beyond the kept ones (a fraction f of its own rows' scale). f = 0 (or the option unset) keeps every contact and is the solve without
this option, bit for bit. The CPU reference takes f from the build (-DD16_X14_IMPACT_MERGE_TOL, options X14_IMPACT_MERGE_TOL, the model
option impact_merge_tol) and at run time (Model14::impact_merge_tol, s14_set_impact_merge_tol). A value of 1e-3 is a derived choice
from a float64 replica of held impacts and of policy rollouts, not a default.
Tests: tests/test_impact_redundant.py (a dependent triple keeps one contact and its ball velocity change is within 1e-3 m/s of the full
solve; the states the cap stops converge; independent contacts are bit identical to f = 0; the reverse of the kept system against
central differences) and tests/test_impact_option.py (the option, its readback and its build name).

The tests that hold it: tests/test_impact_touch.py (the CPU reference: the phase sweeps of the plain shots, the crease set on the held
body still and moving, the fixed-time criterion and its failure without the repositioning, the two-round sweep, the convergence in h,
the touch at the substep's start, the group tolerance over six decades, the planted wedge, two stacked balls taking rounds, and
kTouchGap against the measured float32 error), tests/test_impact_timeline.py (the shared timeline: the floor drop's phase sweep and
its convergence in h, a ball rolling into a resting ball, the grounded kick, a penetrating contact joining the first group, two balls
on the head at staggered times, two touching balls meeting the head, the refused far point, a contact reached only on the corrected
path, a body contact after a floor round taking its event), tests/test_objects_impact.py (the impulse's conditions per round and its
fixed-point reverse at held rows), tests/test_impact_phase_gpu.py (the same phase sweep on the GPU engine), tests/test_touch_adj.py
(the touches' implicit-function derivatives against differences of the search, and the -v_n slope's miss) and tests/test_impact_adj.py
(the reverse on the CPU reference, core/soft/x14/impact_vjp14.h: its whole Jacobian against differences of the phase as a state
map on the shots, the two-round crease, the head pair in one group, the floor, an object pair and their mixed rounds, with three
planted controls that must miss).
