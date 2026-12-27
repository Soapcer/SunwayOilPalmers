"""Offline acceptance tests. Run with python -m unittest -v."""
import io
import json
import unittest
from zipfile import ZipFile

import joblib
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.metrics import accuracy_score, f1_score
from streamlit.testing.v1 import AppTest

from palm import OUT, DATA, ROOT, LABELS, predict

APP = ROOT / "Group6_SunwayOilPalmers_FinalProjectApp.py"


class ProjectTests(unittest.TestCase):
    def test_r_scores_and_separation(self):
        scores = pd.read_csv(OUT / "comparison.csv").set_index("model")
        cv = pd.read_csv(OUT / "validation.csv")
        test = pd.read_csv(OUT / "test.csv")
        self.assertFalse(set(cv.id) & set(test.id))
        self.assertEqual(len(set(cv.id) | set(test.id)), 1222)
        self.assertEqual(set(cv.id), set(pd.read_csv(OUT / "pca.csv").id))
        for name, part in test.groupby("model"):
            self.assertEqual(len(part), 245)
            self.assertAlmostEqual(scores.loc[name].test_accuracy, accuracy_score(part.label, part.predicted))
            self.assertAlmostEqual(scores.loc[name].test_macro_f1,
                                   f1_score(part.label, part.predicted, average="macro"))
            vals = [accuracy_score(g.label, g.predicted)
                    for _, g in cv[cv.model == name].groupby("fold")]
            self.assertEqual(len(vals), 5)
            self.assertAlmostEqual(scores.loc[name].sd_accuracy, np.std(vals, ddof=1))

    @unittest.skipUnless((DATA / "images.csv").exists(), "Run notebook for source checks")
    def test_source_upload_agrees_with_test_predictions(self):
        photos = pd.read_csv(DATA / "images.csv").set_index("id")
        self.assertTrue(photos["hash"].is_unique)
        self.assertEqual(photos.groupby("group").fold.nunique().max(), 1)
        test = pd.read_csv(OUT / "test.csv")
        test = test[test.model == "Tuned dense"]
        model = joblib.load(OUT / "network.joblib")
        with ZipFile(DATA / "palm.zip") as archive:
            for row in test.groupby("label").head(3).itertuples():
                with Image.open(io.BytesIO(archive.read(photos.loc[row.id, "file"]))) as photo:
                    probs = predict(model, photo)
                self.assertEqual(LABELS[probs.argmax()], row.predicted)
                self.assertAlmostEqual(float(max(probs)), row.confidence, places=5)

    def test_story(self):
        app = AppTest.from_file(str(APP), default_timeout=30).run()
        self.assertFalse(app.exception)
        self.assertEqual(app.session_state.story, "Home")
        self.assertFalse(app.file_uploader)
        for asset in ("harvest", "63", "510", "1171"):
            with Image.open(ROOT / "static" / f"{asset}.webp") as image:
                image.verify()
        # Browser navigation sets this key through the cover component.
        app.session_state.story = "Problem"
        app.run()
        self.assertIn("inspect first", app.title[0].value)
        for page, key, options in [("Data", "grade", LABELS),
                                   ("Models", "model", ["Logistic", "Initial dense", "Colour logistic", "Tuned dense"]),
                                   ("Diagnosis", "stage", ["Initial", "Tuned"]),
                                   ("Insights", "clusters", [2, 3, 4]),
                                   ("Recommendation", "demo", LABELS),
                                   ("Try a photo", "demo", LABELS)]:
            app.session_state.story = page
            app.run()
            self.assertFalse(app.exception)
            for opt in options:
                app.segmented_control(key=key).set_value(opt).run()
                self.assertFalse(app.exception)
                self.assertEqual(app.segmented_control(key=key).value, opt)
        sample = json.loads((OUT / "samples.json").read_text())["Ripe"][0]
        photo = OUT / "photos" / f"{sample}.png"
        app.file_uploader[0].upload("fruit.png", photo.read_bytes()).run()
        self.assertFalse(app.exception)
        with Image.open(photo) as im:
            pred = predict(joblib.load(OUT / "network.joblib"), im)
        self.assertEqual(app.metric[0].value, LABELS[pred.argmax()])
        app.file_uploader[0].clear().run()
        app.file_uploader[0].upload("broken.jpg", b"not a jpeg").run()
        self.assertFalse(app.exception)
        self.assertTrue(app.error)


if __name__ == "__main__":
    unittest.main()
