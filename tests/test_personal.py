import unittest

import numpy as np
import pandas as pd

from run_personal_eval import add_history
from run_typing_search import by_person


class PersonalTests(unittest.TestCase):
    def test_future_and_other_people_do_not_change_earlier_comparisons(self):
        df = pd.DataFrame([dict(participant_id=p, block=1, session_id=f"{p}_W{i}",
                                backspace_rate=0.02, median_flight_ms=i*10)
                           for p in ("p1", "p2") for i in range(12)])
        before = add_history(df.sample(frac=1, random_state=42))
        df.loc[6:, "median_flight_ms"] = 10000
        after = add_history(df)
        self.assertTrue(before.delta_median_flight_ms.iloc[:5].isna().all())
        self.assertEqual(before.delta_median_flight_ms.iloc[5], 30)
        pd.testing.assert_series_equal(before.delta_median_flight_ms[:6], after.delta_median_flight_ms[:6])

    def test_retrospective_scaling_has_no_shared_median(self):
        d = pd.DataFrame(dict(person=[1,1,1,2,2], gap=[5, np.nan, 7, 2, 3]))
        a = by_person(d, ["gap"])
        d.loc[3:, "gap"] = 1000
        b = by_person(d, ["gap"])
        np.testing.assert_allclose(a.gap[:3], b.gap[:3])
