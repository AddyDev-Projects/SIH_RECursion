"""The scoring method as specified, pinned case by case.

Each test here corresponds to a stated rule in the project specification, so a
change that silently drifts away from the documented method fails loudly rather
than quietly producing different rankings.
"""
import pytest

from app.core import names, temporal
from app.core.adaptive import classify_distribution
from app.core.fusion import Bonus, SourceScore, fuse
from app.core.uncertainty import Interval, compare


# ---------------------------------------------------------------- name rules --
class TestNameIsAsymmetric:
    """Match: small positive. Mismatch or missing: no effect.

    The asymmetry is a safety property, not a convenience. Records spell the
    same person many ways, so a disagreement is far more likely to be an alias
    or a transliteration than a different human being.
    """

    def test_an_exact_match_scores(self):
        assert names.similarity("Ravi Kumar", "Ravi Kumar") == 1.0

    def test_a_mismatch_has_no_effect_rather_than_penalising(self):
        assert names.similarity("Ravi Kumar", "Anil Sharma") is None

    def test_a_missing_name_has_no_effect(self):
        assert names.similarity("Ravi Kumar", None) is None
        assert names.similarity(None, None) is None
        assert names.similarity("Ravi Kumar", "   ") is None

    def test_honorifics_do_not_change_the_result(self):
        assert names.similarity("Shri Ravi Kumar", "Ravi Kumar") == 1.0
        assert names.similarity("Dr. Priya Menon", "Priya Menon") == 1.0

    def test_a_partial_name_still_corroborates(self):
        score = names.similarity("Ravi Kumar", "Ravi Kumar Singh")
        assert 0 < score < 1

    def test_an_abbreviated_first_name_is_recognised_by_surname_and_initial(self):
        assert names.similarity("R. Kumar", "Ravi Kumar") == pytest.approx(0.5)

    def test_a_shared_initial_alone_is_not_a_match(self):
        # Same first initial, different surname — must not fire.
        assert names.similarity("R. Sharma", "Ravi Kumar") is None

    def test_accents_and_punctuation_are_normalised(self):
        assert names.similarity("José Álvarez", "Jose Alvarez") == 1.0


class TestNameCanOnlyRaiseAScore:
    def test_a_name_bonus_never_lowers_confidence(self):
        sources = [SourceScore("marks", 0.6, 0.5), SourceScore("demographic", 0.4, 0.5)]
        without = fuse(sources).confidence
        with_name = fuse(sources, [Bonus("name", 1.0, 0.12)]).confidence
        assert with_name > without

    def test_a_name_cannot_carry_a_weak_case(self):
        """A name alone must not manufacture a match."""
        weak = fuse([SourceScore("demographic", 0.1, 1.0)], [Bonus("name", 1.0, 0.12)])
        assert weak.confidence < 0.3

    def test_a_bonus_cannot_exceed_one(self):
        strong = fuse([SourceScore("marks", 1.0, 1.0)], [Bonus("name", 1.0, 0.12)])
        assert strong.confidence <= 1.0

    def test_absent_names_leave_coverage_untouched(self):
        """A bonus must not behave like a missing source and deflate coverage.

        This is why name is not an ordinary weighted source: unidentified
        records rarely carry one, so a name source would be absent almost
        always and drag every candidate's coverage down.
        """
        sources = [SourceScore("marks", 0.6, 0.5), SourceScore("demographic", 0.4, 0.5)]
        assert fuse(sources).coverage == fuse(sources, []).coverage == 1.0


# ------------------------------------------------------------ child growth --
class TestHeightIsProjectedThroughGrowth:
    def test_a_childs_height_is_carried_forward(self):
        """A nine-year-old at 132 cm is not 132 cm seven years later."""
        projected, growth = temporal.project_height(
            Interval.exact(132), age_at_observation=9, elapsed_years=7, sex="male")
        assert growth > 25                     # roughly 9 -> 16 on the medians
        assert projected.lo > 150

    def test_the_projection_widens_because_children_vary(self):
        projected, _ = temporal.project_height(
            Interval.exact(132), age_at_observation=9, elapsed_years=7, sex="male")
        assert projected.width > 10            # not asserted as a point value

    def test_an_adult_height_is_not_projected(self):
        projected, growth = temporal.project_height(
            Interval.exact(170), age_at_observation=34, elapsed_years=7, sex="male")
        assert growth == 0.0
        assert projected == Interval.exact(170)

    def test_growth_stops_at_maturity(self):
        """Projecting a 16-year-old forward 20 years must not add 20 years of growth."""
        _, growth = temporal.project_height(
            Interval.exact(160), age_at_observation=16, elapsed_years=20, sex="male")
        assert 0 < growth < 15

    def test_girls_reach_final_height_earlier_than_boys(self):
        boys = temporal.expected_growth_cm(13, 18, "male")
        girls = temporal.expected_growth_cm(13, 18, "female")
        assert boys > girls

    def test_unrecorded_sex_falls_between_the_two_curves(self):
        male = temporal.expected_growth_cm(10, 16, "male")
        female = temporal.expected_growth_cm(10, 16, "female")
        unknown = temporal.expected_growth_cm(10, 16, None)
        assert min(male, female) <= unknown <= max(male, female)

    def test_projection_turns_a_false_contradiction_into_agreement(self):
        """The whole point: without it, the correct match looks wrong.

        A child reported at 132 cm, found seven years later measuring 165 cm.
        Compared raw, that is a 33 cm gap and a penalty. Compared through the
        growth medians, it is agreement.
        """
        recorded = Interval.exact(132)
        found = Interval.exact(165)

        raw = compare(recorded, found, decay=14, neutral_gap=2)
        projected, _ = temporal.project_height(recorded, 9, 7, "male")
        grown = compare(projected, found, decay=14, neutral_gap=2)

        assert raw == -1.0                     # saturated penalty
        assert grown > 0.5                     # recognised as the same person


class TestAttributeDecay:
    def test_build_loses_weight_over_a_long_absence(self):
        """Specified: build is dampened by elapsed time."""
        fresh = temporal.decay_multiplier("build", 0.0)
        stale = temporal.decay_multiplier("build", 8.0)
        assert fresh == 1.0
        assert stale < 0.3

    def test_marks_do_not_decay(self):
        assert temporal.decay_multiplier("marks", 20.0) == 1.0

    def test_physical_attributes_decay_faster_for_minors(self):
        adult = temporal.decay_multiplier("height", 5.0, subject_was_minor=False)
        minor = temporal.decay_multiplier("height", 5.0, subject_was_minor=True)
        assert minor < adult


# ------------------------------------------------- confidence distribution --
class TestConfidenceDistribution:
    @staticmethod
    def _candidates(*values):
        return [{"confidence": v} for v in values]

    def test_a_clear_leader_is_concentrated(self):
        d = classify_distribution(self._candidates(0.82, 0.55, 0.41))
        assert d["shape"] == "concentrated"
        assert d["needs_question"] is False

    def test_a_tight_field_is_distributed_and_asks(self):
        d = classify_distribution(self._candidates(0.61, 0.60, 0.58, 0.57))
        assert d["shape"] == "distributed"
        assert d["needs_question"] is True
        assert d["contenders"] >= 3

    def test_a_single_candidate_needs_no_question(self):
        d = classify_distribution(self._candidates(0.44))
        assert d["shape"] == "concentrated"
        assert d["needs_question"] is False

    def test_an_empty_ranking_is_reported_not_crashed(self):
        d = classify_distribution([])
        assert d["shape"] == "empty"
        assert d["needs_question"] is False


# ------------------------------------------------ signed scores in fusion --
class TestNegativeEvidenceReachesTheRanking:
    def test_a_contradiction_lowers_confidence_below_a_missing_field(self):
        """Contradicted must rank below unrecorded, which ranks below agreeing."""
        agrees = fuse([SourceScore("demographic", 0.9, 0.5), SourceScore("marks", 0.5, 0.5)])
        silent = fuse([SourceScore("demographic", None, 0.5), SourceScore("marks", 0.5, 0.5)])
        conflicts = fuse([SourceScore("demographic", -0.8, 0.5), SourceScore("marks", 0.5, 0.5)])
        assert agrees.confidence > silent.confidence > conflicts.confidence

    def test_confidence_never_goes_negative(self):
        result = fuse([SourceScore("demographic", -1.0, 1.0)])
        assert result.confidence == 0.0


# ------------------------------------------------------ end to end, on data --
class TestTheMethodOnRealRecords:
    """The rules above, exercised through the whole pipeline rather than in isolation."""

    @staticmethod
    def _case(number, **kw):
        from datetime import datetime
        now = datetime.now()
        base = dict(
            case_number=number, case_type="unidentified", sex="Female",
            age_mode="range", age_lo=24, age_hi=26, age_observed_on=now,
            height_mode="exact", height_lo=160, height_hi=160,
            last_seen_at=now, lat=12.97, lon=77.59, state="Karnataka",
            location_text="Bengaluru, Karnataka", priority="ACTIVE",
        )
        base.update(kw)
        from app.db.models import Case
        return Case(**base)

    def test_a_different_name_scores_exactly_the_same_as_no_name(self, db):
        """The safety property, measured on a real run rather than asserted.

        If a disagreeing name ever cost a candidate anything, an alias or a
        transliteration could push the correct person down the ranking.
        """
        from app.core import pipeline

        probe = self._case("SPEC-NAME-PROBE", case_type="missing", name="Priya Sharma")
        same = self._case("SPEC-NAME-SAME", name="Priya Sharma")
        diff = self._case("SPEC-NAME-DIFF", name="Anjali Reddy")
        blank = self._case("SPEC-NAME-NONE", name=None)
        db.add_all([probe, same, diff, blank])
        db.commit()

        found = {c["case"].case_number: c["confidence"]
                 for c in pipeline.run_match(db, probe)["candidates"]}

        assert found["SPEC-NAME-DIFF"] == found["SPEC-NAME-NONE"]
        assert found["SPEC-NAME-SAME"] > found["SPEC-NAME-NONE"]

    def test_a_child_missing_for_years_still_matches_their_grown_self(self, db):
        """Reported at 132 cm aged 9; recovered at 165 cm seven years later.

        Compared literally these records contradict each other on both age and
        height. This is the case the whole time-aware design exists to catch.
        """
        from datetime import datetime, timedelta

        from app.core import pipeline

        then = datetime.now() - timedelta(days=int(365.2425 * 7))
        child = self._case(
            "SPEC-CHILD", case_type="missing", name="Ravi Kumar", sex="Male",
            age_mode="exact", age_lo=9, age_hi=9, age_observed_on=then,
            height_mode="exact", height_lo=132, height_hi=132, last_seen_at=then,
        )
        grown = self._case(
            "SPEC-GROWN", sex="Male", age_mode="range", age_lo=15, age_hi=17,
            height_mode="exact", height_lo=165, height_hi=165,
        )
        db.add_all([child, grown])
        db.commit()

        result = pipeline.run_match(db, child)
        hit = next(c for c in result["candidates"] if c["case"].case_number == "SPEC-GROWN")
        demo = hit["detail"]["demographic"]

        assert demo["height_growth_applied_cm"]["probe"] > 25
        assert demo["height"] > 0.5          # agreement, not the -1.0 of a raw compare
        assert demo["age"] > 0.5


# ------------------------------------------------- what the search searches --
class TestTheSearchDirection:
    """A record is only ever compared with the opposite type.

    The purpose is to connect a missing-person report to an unidentified
    person. Comparing two missing-person reports with each other produces
    confident-looking nonsense, so the constraint is enforced in SQL at the
    first stage rather than filtered out afterwards.
    """

    @staticmethod
    def _pair(db):
        """Four fresh records: two of each type.

        Case numbers are unique per call because the test database is shared
        across the session — reusing a fixed number raises on the second test
        and leaves the session poisoned for the rest of the file.
        """
        from datetime import datetime
        from uuid import uuid4

        from app.db.models import Case
        now = datetime.now()
        tag = uuid4().hex[:8]
        common = dict(
            sex="Female", age_mode="range", age_lo=30, age_hi=34, age_observed_on=now,
            height_mode="exact", height_lo=158, height_hi=158, last_seen_at=now,
            lat=19.07, lon=72.87, state="Maharashtra",
            location_text="Mumbai, Maharashtra", priority="ACTIVE",
        )
        rows = [
            Case(case_number=f"DIR-MISSING-A-{tag}", case_type="missing", name="Asha Patil", **common),
            Case(case_number=f"DIR-MISSING-B-{tag}", case_type="missing", name="Meera Joshi", **common),
            Case(case_number=f"DIR-UNID-A-{tag}", case_type="unidentified", name=None, **common),
            Case(case_number=f"DIR-UNID-B-{tag}", case_type="unidentified", name=None, **common),
        ]
        db.add_all(rows)
        db.commit()
        return {r.case_number.rsplit("-", 1)[0]: r for r in rows}

    def test_a_missing_person_is_searched_against_unidentified_records(self, db):
        from app.core import pipeline

        rows = self._pair(db)
        out = pipeline.run_match(db, rows["DIR-MISSING-A"])
        returned = out["candidates"] + out["withheld"]

        assert returned, "the run produced nothing at all"
        assert {c["case"].case_type for c in returned} == {"unidentified"}
        assert rows["DIR-MISSING-B"].case_number not in {c["case"].case_number for c in returned}

    def test_an_unidentified_record_is_searched_against_missing_persons(self, db):
        from app.core import pipeline

        rows = self._pair(db)
        out = pipeline.run_match(db, rows["DIR-UNID-A"])
        returned = out["candidates"] + out["withheld"]

        assert returned
        assert {c["case"].case_type for c in returned} == {"missing"}

    def test_a_record_is_never_matched_against_itself(self, db):
        from app.core import pipeline

        rows = self._pair(db)
        out = pipeline.run_match(db, rows["DIR-MISSING-A"])
        returned = out["candidates"] + out["withheld"]
        assert rows["DIR-MISSING-A"].case_number not in {c["case"].case_number for c in returned}


class TestNothingFoundIsStillAnAnswer:
    """An empty ranking must say what was compared, not go blank.

    "No lead" and "four records were compared and none reached the bar" are
    different findings. Only the second tells an officer whether to widen the
    search or trust the result.
    """

    def test_records_below_the_floor_stay_reachable(self, db, monkeypatch):
        """Raise the floor above everything and the run must still report what it compared."""
        from app.config import settings
        from app.core import pipeline

        rows = TestTheSearchDirection._pair(db)
        monkeypatch.setattr(settings, "min_confidence_returned", 0.999)

        out = pipeline.run_match(db, rows["DIR-MISSING-A"])

        assert out["candidates"] == [], "nothing should clear a 99.9% floor"
        assert out["withheld"], "the compared records vanished instead of being withheld"
        assert out["confidence_floor"] == 0.999
        for c in out["withheld"]:
            assert c["confidence"] < 0.999
            assert c["case"].case_type == "unidentified"

    def test_the_two_sets_are_split_exactly_on_the_floor(self, db):
        from app.core import pipeline

        rows = TestTheSearchDirection._pair(db)
        out = pipeline.run_match(db, rows["DIR-UNID-A"])
        floor = out["confidence_floor"]

        assert all(c["confidence"] >= floor for c in out["candidates"])
        assert all(c["confidence"] < floor for c in out["withheld"])

    def test_withheld_records_carry_no_evidence_narrative(self, db, monkeypatch):
        """They are shown as compared-and-rejected, not as leads worth reading."""
        from app.config import settings
        from app.core import pipeline

        rows = TestTheSearchDirection._pair(db)
        monkeypatch.setattr(settings, "min_confidence_returned", 0.999)

        out = pipeline.run_match(db, rows["DIR-MISSING-A"])
        assert all(c["evidence"] == [] for c in out["withheld"])
