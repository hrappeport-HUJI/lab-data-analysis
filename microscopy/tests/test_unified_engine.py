"""Small synthetic fixtures. No microscope inputs or external lab package needed."""
import numpy as np
import pytest
from scipy import ndimage as ndi

from microscopy.engine.tracker import Action, run_position
from microscopy.engine.septum_filament import band, profile


def rod(length=36, shape=(128, 192), width=12):
    y, x = np.indices(shape)
    return (((abs(x-shape[1]//2) < length/2) &
             (abs(y-shape[0]//2) < width/2))).astype(np.int32)


def phase(labels):
    return np.where(labels > 0, 50., 120.)


def replay(labels, images=None, **options):
    return run_position(range(len(labels)), labels, labels,
                        list(map(phase, labels)) if images is None else images, **options)


def test_shift_and_identity():
    seed = rod()
    labels = [ndi.shift(seed, (s, 2), order=0) for s in (0, -17, -5)]
    result = replay(labels)
    assert [q.shift.dy for q in result.quality] == pytest.approx([0, 17, -12], abs=.5)
    assert result.quality[1].shift.n_pairs == 1
    assert result.founders[0].decision == "no_division"


def test_recover_raw_then_phase_then_filtered():
    m = rod()
    z = np.zeros_like(m)
    filtered = [m, z, z, m]
    raw = [m, m*47, z, m]
    images = [phase(m)]*4
    e = run_position(range(4), raw, filtered, images).founders[0]
    assert e.decision == "no_division" and "faint_recovered" in e.flags
    assert [o.source for o in e.observations] == ["filtered", "raw", "phase", "filtered"]
    assert e.observations[1].labels == (47,)
    assert not filtered[1].any()


def division_movie():
    m = rod(56)
    neck = m.copy()
    neck[56:62, 93:100] = neck[67:73, 93:100] = 0
    split = m.copy()
    split[:, 93:100] = 0
    split[:, 100:] *= 2
    labels = [rod(32), rod(43), neck, neck, split, split, split]
    images = list(map(phase, labels))
    images[3][:, 94:99] = 120
    return labels, images


def test_three_definitions_and_stop_after_confirmation():
    labels, images = division_movie()
    e = replay(labels, images).founders[0]
    assert e.decision == "division"
    assert [e.lower_frame, e.div_frame_kink, e.div_frame_septum,
            e.div_frame_separation, e.confirmation_frame, e.last_valid_frame] == [3, 2, 3, 4, 5, 5]
    assert e.deltas["separation_minus_kink"] == 2
    assert replay(labels[:5], images[:5]).founders[0].decision == "lost"


def test_curved_filament_and_distal_chain_ridges():
    y, x = np.indices((164, 448))
    mask = (np.abs(y-78-25*np.sin(x/66)) <= 6) & (x > 48) & (x < 396)
    im = phase(mask)
    f = profile(mask, im-120)
    assert f.morphology == "continuous" and 347 < f.length < 380
    assert len(f.widths) == len(f.septum) == len(f.centerline)
    im[:, 80:86] = im[:, 330:336] = 120.
    chain = profile(mask, im-120)
    assert chain.morphology == "chain" and len(chain.ridges) == 2
    assert band(f.length) == "300-400"
    assert [band(x) for x in [99, 100, 180, 400, 401]] == [None, "100-179", "180-299", "300-400", None]


def test_local_qc_and_relative_persistence_in_dense_field():
    m = rod(135, (256, 320))
    m[:115, :] = 2
    im = phase(m)
    im[m == 2] = 143
    r = replay([m]*2, [im]*2, control_median_division_length=60)
    assert (m > 0).mean() > .4
    assert r.quality[0].tiles[0][0].status == "buckled_3d"
    assert r.founders[0].filament_onset == 0
    assert r.founders[0].observations[0].length_band == "100-179"
    assert r.founders[1].gaps == [0]


def test_defocus_and_missing_frames_cannot_prove_a_negative():
    m = rod()
    im = phase(m)
    for r in (replay([m]*3, [im, im*0, im]), replay([m]*3, bad_frames={1}),
              run_position([0, 2], [m]*3, [m]*3, [im]*3)):
        e = r.founders[0]
        assert e.gaps == [1] and e.decision == "lost"
        assert e.observations[-1].outcome == "abstain"


def test_composite_gate_spares_elongating_singlet():
    paired = rod(54)
    paired[56:62, 92:101] = paired[67:73, 92:101] = 0
    assert "f0_doublet" in replay([paired]*6).founders[0].flags
    assert "f0_doublet" not in replay([rod(s) for s in range(32, 56, 4)]).founders[0].flags


def test_merged_identity_and_invalid_plugin():
    pair = rod(60)
    pair[:, 95:98] = 0
    pair[:, 98:] *= 2
    merged = rod(60)
    assert all("merge/contact" in e.flags for e in replay([pair, merged]).founders)
    with pytest.raises(ValueError, match="duplicate owner"):
        replay([pair, merged], adapter=lambda p: {i: Action("continue", (1,)) for i in p.predicted})


def test_fragment_ownership_and_scorer_rows():
    labels, images = division_movie()
    for m in labels[4:]:
        m[:, 111:][m[:, 111:] == 2] = 3
    r = replay(labels, images)
    row, = r.rows()
    assert row["decision"] == "division" and "fragmented_split" in row["flags"]
    assert set(r.founders[0].observations[-1].labels) == {1, 2, 3}
    assert row["observed_frames"] == list(range(6))
    assert row["physical_separation"] == 4
    assert row["first_kink_or_constriction"] == 2
    assert row["visible_septum"] == 3


def test_multiple_raw_cores_and_halo_debris():
    from microscopy.engine.faint_recovery import early
    m = rod()
    raw = m.copy()
    raw[:, 96:] *= 2
    e = run_position(range(3), [raw]*3, [m]*3, [phase(m)]*3).founders[0]
    assert "f0_doublet" in e.flags
    small = rod(12, width=6).astype(bool)
    diff = np.where(small, -5., 35.)
    assert early(small, diff, small, profile(small, diff), 1).debris


def test_blur_breaks_continuity_and_false_recovery_is_rejected():
    m = rod()
    im = phase(m)
    r = replay([m]*3, [im, ndi.gaussian_filter(im, 5), im])
    assert r.founders[0].gaps == [1] and r.founders[0].decision == "lost"
    from microscopy.engine.faint_recovery import recover
    z = np.zeros_like(m)
    assert recover(np.argwhere(m), z, z, phase(z), .4, [], z) is None


def test_late_filament_keeps_identity_and_divides():
    m = rod(134)
    split = m.copy()
    split[:, 94:99] = 0
    split[:, 99:] *= 2
    other = np.roll(rod(24), 33, axis=0)*4
    r = replay([other, other+m, other+m, other+split, other+split], control_median_division_length=60)
    assert r.founders[0].decision == "no_division"
    e, = r.filaments
    assert e.decision == "division" and e.filament_onset == 1
    assert e.div_frame_separation == 3 and "dividing_filament" in e.flags


def test_challenger_schema_is_identical():
    from microscopy.engine.tracker import associate
    labels, images = division_movie()
    seen = []
    def plugin(pair):
        seen.append(pair.frame)
        return associate(pair)
    assert list(replay(labels, images, adapter=plugin).rows()) == list(replay(labels, images).rows())
    assert seen == list(range(1, 6))


def test_never_relabel_separation_as_septum():
    labels, _ = division_movie()
    labels[4:] = [rod(56) for _ in range(3)]
    for m in labels[4:]:
        m[:, 96:] *= 2
    e = replay(labels).founders[0]
    assert e.div_frame_separation == 4
    assert e.div_frame_septum is None and e.deltas["septum_minus_kink"] is None
    assert "incomplete_definitions" in e.flags


def test_truncated_window_has_no_negative_evidence_beyond_its_last_frame():
    from microscopy.events import first_observation_gap
    row, = replay([rod()]*3).rows()
    assert row["decision"] == "no_division"
    assert first_observation_gap(range(4), row["observed_frames"]) == (2, 3)


def test_dense_phase_outlier_recovers_late_jump_with_tile_and_centroid_votes():
    from microscopy.engine.registration import register
    # Dense spacing makes nearest neighbours ambiguous before alignment. One
    # saturated, unrelated region overwhelms the whole-image correlation.
    rng = np.random.default_rng(150)
    centers = rng.uniform(20, 360, (700, 2))
    dots = np.zeros((384, 384))
    dots[tuple(centers.astype(int).T)] = 1
    a = ndi.gaussian_filter(dots, 2)
    b = ndi.shift(a, (-12, 1), order=0)
    a[:128, :128] = rng.normal(size=(128, 128))
    b[:128, :128] = rng.normal(size=(128, 128))
    s = register((a, 1, centers), (b, 1, centers + [-12, 1]))
    assert s.source == "tiles+centroid" and s.accepted and s.n_pairs >= 650
    assert [s.dy, s.dx] == pytest.approx([12, -1], abs=.5)
    # No fallback from bad tiles or random reciprocal neighbours alone.
    assert not register((a, 1, centers), (rng.normal(size=a.shape), 1,
                         rng.uniform(20, 360, centers.shape))).accepted


def test_daughter_majority_belonged_to_a_neighbour():
    from microscopy.engine.tracker import Pair, _catalog, associate
    from microscopy.engine.registration import Shift
    previous = rod(40)
    previous[59:70, 116:137] = 2
    current = previous.copy()
    current[59:70, 108:116] = 2
    pair = Pair(1, Shift(), previous, current, {1: np.argwhere(previous == 1)}, *_catalog(current))
    assert associate(pair)[1].outcome == "merge/contact"


def test_clipped_founder_requires_visible_daughter_evidence():
    from microscopy.engine.registration import Shift
    labels, _ = division_movie()
    clipped = [m[64:] for m in labels]
    assert replay(clipped).founders[0].decision == "exclude"
    # Both daughters fully enter the field at the confirmation frame.
    clipped[5:] = [np.roll(m, 8, axis=0) for m in clipped[5:]]
    shifts = [Shift() for m in clipped]
    shifts[5] = Shift(dy=-8)
    assert replay(clipped, shifts=shifts).founders[0].decision == "division"


def test_rejected_shared_correction_censors_even_perfect_masks():
    from microscopy.engine.registration import Shift
    r = replay([rod()]*3, shifts=[Shift(), Shift(accepted=False), Shift()])
    assert r.founders[0].decision == "lost" and r.founders[0].gaps == [1]


def test_clipping_does_not_excuse_a_merge_with_an_existing_neighbour():
    from microscopy.engine.tracker import Pair, _catalog, associate
    from microscopy.engine.registration import Shift
    previous = np.zeros((64, 96), dtype=int)
    previous[20:30, :10] = 1
    previous[20:30, 10:35] = 2
    current = (previous > 0).astype(int)
    def action():
        pair = Pair(1, Shift(), previous, current, {1: np.argwhere(previous == 1)}, *_catalog(current))
        return associate(pair)[1].outcome
    assert action() == "merge/contact"
    previous[previous == 2] = 0
    assert action() == "continue"


def test_fine_tiles_recover_only_spatially_distributed_centroid_supported_shift():
    from microscopy.engine.registration import register
    rng = np.random.default_rng(5)
    centers = rng.uniform(25, 740, (1000, 2))
    a = rng.normal(size=(768, 768))
    b = ndi.shift(a, (-10, 4), order=0)
    # One high-power, incoherent subregion spoils every coarse tile.
    for y in range(0, 768, 256):
        for x in range(0, 768, 256):
            a[y:y+128, x:x+128] = rng.normal(scale=100, size=(128, 128))
            b[y:y+128, x:x+128] = rng.normal(scale=100, size=(128, 128))
    s = register((a, 1, centers), (b, 1, centers+[-10, 4]))
    assert s.accepted and s.source == "tiled_6x6"
    assert [s.dy, s.dx] == pytest.approx([10, -4], abs=.5)
    coarse, fine = s.tile_checks
    assert coarse["eligible"] == 0
    assert fine["inliers"] == fine["eligible"] == len(fine["residuals"]) == 27
    assert fine["regions"] == 9 and fine["n_pairs"] == fine["total_pairs"] == 1000
    assert not register((a, 1, centers), (b, 1, rng.uniform(25, 740, centers.shape))).accepted
    # Even unanimous tiles confined to one strip cannot support the field.
    a[256:] = b[256:] = 0
    s = register((a, 1, centers), (b, 1, centers+[-10, 4]))
    assert not s.accepted and s.tile_checks[-1]["regions"] == 3


def neighbours(length=48):
    m = rod(length)
    m[:, 96:] *= 2
    return m


def fixed_movie(labels, images=None, **options):
    from microscopy.engine.registration import Shift
    return replay(labels, images, shifts=[Shift() for _ in labels], **options)


def test_stationary_pair_retains_both_identities_and_distinct_negative_evidence():
    m = neighbours()
    a, b = fixed_movie([m]*8).rows()
    assert (a["partner_id"], b["partner_id"]) == (2, 1)
    for row in (a, b):
        assert row["is_doublet"] and row["decision"] == "no_division"
        assert row["observed_frames"] == list(range(8))
        assert len(row["phase_votes"]) == 6 and row["division_frame"] is None


def test_phase_contact_must_repeat_from_origin_without_a_bridge():
    m = neighbours()
    apart = m.copy()
    apart[:, 95:98] = 0
    for images in ([phase(m), phase(apart), phase(apart)], [phase(apart), phase(m), phase(m)]):
        assert all(e.partner_id is None for e in fixed_movie([m]*3, images).founders)
    triple = m.copy()
    triple[:, 108:][triple[:, 108:] == 2] = 3
    assert all(e.partner_id is None for e in fixed_movie([triple]*3).founders)


@pytest.mark.parametrize("mode", ["growth", "split", "stopped_partner"])
def test_pair_exclusion_is_symmetric_even_when_partner_stopped(mode):
    m = neighbours()
    new = neighbours(66) if mode == "growth" else m.copy()
    if mode != "growth":
        new[:, :84][new[:, :84] == 1] = 3
    if mode == "stopped_partner":
        new[new == 2] = 0
    result = fixed_movie([m, m, new, new])
    for row in result.rows():
        assert row["decision"] == "exclude" and "f0_doublet" in row["flags"]
        assert row["division_frame"] is None and row["physical_separation"] is None
    if mode == "stopped_partner":
        assert result.founders[1].last_valid_frame == 1


def test_single_label_uses_independent_phase_neck_repeated_from_origin():
    m = rod(54)
    silhouette = m.copy()
    silhouette[56:62, 92:101] = silhouette[67:73, 92:101] = 0
    images = [phase(silhouette)]*2 + [phase(rod(74))]
    e, = fixed_movie([m, m, rod(74)], images).founders
    assert e.decision == "exclude" and "f0_doublet" in e.flags
    assert not e.diagnostics[0]["early"]["notch"] and e.phase_votes[0]["phase_neck"]
    assert "f0_doublet" not in fixed_movie([m]*3, [phase(m)]+images[:2]).founders[0].flags


def test_clipped_split_waits_for_interior_links_and_cannot_cross_a_gap():
    from microscopy.engine.registration import Shift
    movie, _ = division_movie()
    clipped = [m[64:] for m in movie]
    labels = clipped + [np.roll(clipped[-1], 8, axis=0)]
    shifts = [Shift()]*7 + [Shift(dy=-8)]
    e, = replay(labels, shifts=shifts).founders
    assert e.decision == "division" and "clipped_daughters" in e.flags
    assert (e.div_frame_separation, e.confirmation_frame) == (4, 7)
    assert replay(clipped, shifts=shifts).founders[0].decision == "exclude"
    e, = replay(labels, shifts=shifts, bad_frames={6}).founders
    assert e.decision == "exclude" and e.gaps == [6] and e.upper_frame is None
    labels[6] = clipped[2]
    assert replay(labels, shifts=shifts).founders[0].decision == "exclude"


def test_consensus_caps_kink_plus_two_at_separation_and_ignores_septum():
    from microscopy.engine.tracker import Event, Observation, finalize
    for kink, expected in [(1, 3), (3, 4), (None, 4)]:
        e = Event("", 1, 1, 0, 0, decision="division")
        for frame in range(6):
            e.observations.append(Observation(frame, "divide" if frame >= 4 else "continue",
                area=100 if not frame else 150, length=30, waist=.5 if frame == kink else 1.,
                solidity=.9, ridges=(3.,) if frame == 1 else (), septum_prominence=.21))
        finalize(e)
        assert (e.div_frame_kink, e.div_frame_septum, e.div_frame_separation) == (kink, 1, 4)
        assert e.upper_frame == expected and e.lower_frame == expected-1


@pytest.mark.parametrize("blur", [False, True])
def test_buckled_tile_requires_usable_cell_optics(blur):
    m = rod()
    crowded = m.copy()
    crowded[:44] = crowded[85:] = 2
    im = phase(m)
    later = ndi.gaussian_filter(im, 6) if blur else im
    result = fixed_movie([m, crowded], [im, later], grid=1)
    assert result.quality[1].local([[64, 96]], m.shape) == "buckled_3d"
    e, = result.founders
    assert e.decision == ("lost" if blur else "no_division")
    assert ("local_optics_override" in e.flags) != blur
    assert next(d["override"] for d in e.diagnostics if "override" in d) != blur


def test_abstention_refines_small_residual_but_never_steals_or_fills_gap():
    m = rod(width=3)
    m[65] = 0
    m = np.roll(m, 8, axis=0)
    moved = np.roll(m, 2, axis=0)
    e, = fixed_movie([m, moved]).founders
    assert e.decision == "no_division" and "phase_refined" in e.flags
    check = next(d for d in e.diagnostics if "abstain" in d)
    assert check["abstain"] == "no_overlap" and check["refinement_yx"] == [2, 0]
    blank = np.zeros_like(m)
    e, = fixed_movie([m, blank, moved]).founders
    assert e.decision == "lost" and e.gaps == [1]
    # The new label already continues the second founder. A translated
    # high-correlation phase patch cannot take it away from that owner.
    two = m + 2*moved
    a, b = fixed_movie([two, moved], [phase(m), phase(moved)]).founders
    assert a.decision == "lost" and b.decision == "no_division"
    assert "phase_refined" not in a.flags


def test_partial_filtered_overlap_recovers_eroded_cell_and_vetoes_neighbor():
    m = rod()
    fragment = m.copy()
    fragment[:, 86:] = 0
    # Unclaimed eroded nub with intact phase (r >= 0.90) recovers cleanly.
    e, = fixed_movie([m, fragment], [phase(m)]*2).founders
    log = next(d for d in e.diagnostics if "abstain" in d)
    assert log["abstain"] == "low_primary_overlap" and "recovery_veto" not in log
    assert e.gaps == [] and e.decision == "no_division"
    # When phase itself changed/vanished (low correlation), recovery must stay vetoed.
    anchor = np.roll(m, -30, axis=0)
    both0 = np.where(anchor > 0, 2, m)
    both1 = np.where(anchor > 0, 2, fragment)
    e2 = fixed_movie([both0, both1], [phase(both0), phase(both1)], grid=1).founders[0]
    log2 = next(d for d in e2.diagnostics if "abstain" in d)
    assert log2["recovery_veto"] == "filtered_overlap" and e2.decision == "lost"


def test_lost_pair_without_growth_stays_unresolved():
    m = neighbours()
    a, b = fixed_movie([m, m, rod(48)]).rows()
    for row in (a, b):
        assert row["decision"] == "lost" and row["is_doublet"]
        assert row["gaps"] == [2] and row["division_frame"] is None


def test_growing_pair_keeps_audit_and_suppresses_cached_partner_call():
    r = fixed_movie([neighbours()]*2 + [neighbours(66)])
    # A cached terminal call must not escape through the unmatched row.
    e = r.founders[1]
    e.decision, e.upper_frame, e.div_frame_separation = "division", 1, 2
    assert all(row["decision"] == "exclude" and row["division_frame"] is None
               and row["div_frame_separation"] is None for row in r.rows())


@pytest.mark.parametrize("n,expected", [(5, "too_many_fragments"), (4, "excessive_area")])
def test_fragment_abstention_has_specific_cause(n, expected):
    from microscopy.engine.tracker import Pair, _catalog, associate
    from microscopy.engine.registration import Shift
    previous = np.zeros((80, 140), dtype=int)
    previous[35:45, 20:120] = 1
    current = np.zeros_like(previous)
    for i in range(n):
        current[30:50, 20+i*100//n:20+(i+1)*100//n] = i+1
    pair = Pair(1, Shift(), previous, current, {1: np.argwhere(previous)}, *_catalog(current))
    assert associate(pair)[1] == Action("abstain", reason=expected)


def test_buckled_tile_cannot_override_a_merge_or_rejected_registration():
    from microscopy.engine.registration import Shift
    for initial, shift in ((neighbours(), Shift()), (rod(48), Shift(accepted=False))):
        crowded = rod(48)
        crowded[:44] = crowded[85:] = 2
        im = phase(initial)
        result = replay([initial, crowded], [im, im], grid=1, shifts=[Shift(), shift])
        assert result.quality[1].status == "buckled_3d"
        for e in result.founders:
            assert e.decision == "lost" and e.gaps == [1] and "local_optics_override" not in e.flags


def test_competing_local_phase_retries_have_no_first_claimant():
    m = np.roll(rod(width=2), 8, axis=0)
    two = np.roll(m, -2, axis=0) + 2*np.roll(m, 2, axis=0)
    r = fixed_movie([two, m], grid=1)
    for e in r.founders:
        assert e.decision == "lost" and e.gaps == [1]
        assert any(d.get("refinement_veto") == "contested" for d in e.diagnostics)


def test_pair_support_follows_registered_positions_and_can_repeat_after_one_miss():
    from microscopy.engine.registration import Shift
    m = neighbours()
    moved = np.roll(m, 15, axis=0)
    fragmented = moved.copy()
    fragmented[:, 95:98] = 0
    images = [phase(m), phase(fragmented), phase(moved)]
    r = replay([m, moved, moved], images, shifts=[Shift(), Shift(dy=-15), Shift()])
    for e in r.founders:
        assert e.decision == "no_division" and e.partner_id is not None
        assert [vote["partner"] for vote in e.phase_votes] == [e.partner_id, None, e.partner_id]


def test_fragmented_clipped_split_is_excluded_even_if_daughters_enter_later():
    from microscopy.engine.registration import Shift
    labels, _ = division_movie()
    clipped = [m[64:] for m in labels]
    clipped[4][:, 111:][clipped[4][:, 111:] == 2] = 3
    clipped[5:] = [np.roll(m, 8, axis=0) for m in clipped[5:]]
    shifts = [Shift() for _ in clipped]
    shifts[5] = Shift(dy=-8)
    e, = replay(clipped, shifts=shifts).founders
    assert e.decision == "exclude" and "fragmented_split" in e.flags


def test_consensus_counts_two_structure_steps():
    from microscopy.engine.tracker import Event, Observation, finalize
    e = Event("", 1, 1, 0, 0, decision="division", expected_frame_step=3)
    for frame in range(2, 20, 3):
        e.observations.append(Observation(frame, "divide" if frame >= 14 else "continue",
                                         area=100 if frame == 2 else 150, length=30,
                                         waist=.5 if frame == 5 else 1., solidity=.9))
    finalize(e)
    assert (e.div_frame_kink, e.upper_frame, e.div_frame_separation) == (5, 11, 14)
