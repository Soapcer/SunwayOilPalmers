"""Interactive briefing for a plantation harvest supervisor."""
import json
import joblib
import pandas as pd
import streamlit as st
from PIL import Image
from palm import LABELS, OUT, ROOT, SOURCE, predict, prepare
from front import PHOTO, front_page

st.set_page_config(page_title="Oil palm ripeness | SunwayOilPalmers",
                   page_icon=str(ROOT / "static" / "palm.png"), layout="wide")


@st.cache_data(max_entries=2)
def tables(version):
    return {name: pd.read_csv(OUT / (name + ".csv"))
            for name in ("counts", "comparison", "test", "pca")}


@st.cache_resource(max_entries=1)
def load_model(version):
    return joblib.load(OUT / "network.joblib")


def chart(name, alt):
    st.image(str(OUT / f"{name}.png"), width="stretch", alt=alt)


def gallery(ids, captions):
    for start in range(0, len(ids), 3):
        columns = st.columns(3)
        for col, i, text in zip(columns, ids[start:start+3], captions[start:start+3]):
            col.image(str(OUT / "photos" / f"{i}.png"), width="stretch",
                      alt=f"Fruit bunch photo {i}. {text}", caption=text)


def choice(title, options, default, key):
    return st.segmented_control(title, options, default=default, required=True, key=key)


def summary(scores):
    rows = []
    for model, row in scores.iterrows():
        rows.append({"Model": model,
                     "Validation accuracy": f"{row.cv_accuracy:.1%} ± {row.sd_accuracy:.1%}",
                     "Validation F1": f"{row.cv_f1:.3f} ± {row.sd_f1:.3f}",
                     "Test accuracy": f"{row.test_accuracy:.1%}",
                     "Test F1": f"{row.test_macro_f1:.3f}"})
    return pd.DataFrame(rows)


page = front_page()
if page == "Home":
    st.stop()
if not (OUT / "samples.json").exists() or not (OUT / "network.joblib").exists():
    st.error("The saved analysis is incomplete. Run the report notebook in the project folder.")
    st.stop()

data = tables((OUT / "samples.json").stat().st_mtime_ns)
samples = json.loads((OUT / "samples.json").read_text())
scores = data["comparison"].set_index("model")
test = data["test"]
net = test[test.model == "Tuned dense"]
ripe = net[net.label == "Ripe"]
missed = int((ripe.predicted != "Ripe").sum())
correct = int((net.predicted == net.label).sum())

with st.container(horizontal_alignment="center"):
    with st.container(width=860):
        if page == "Problem":
            st.title("Which bunches should a crew inspect first?")
            st.markdown("Imagine a harvest supervisor at **Kuala Lumpur Kepong Berhad (KLK)** "
                        "reviewing photos from a plantation. A ripeness prediction could help "
                        "the supervisor prioritise inspections. A trained grader would still "
                        "decide whether to cut each bunch.")
            gallery([samples[c][0] for c in LABELS], list(LABELS))
            st.caption("Development photos from Kaggle · KLK is the proposed user for this study.")
            with st.expander("Why a wrong grade matters", icon=":material/eco:"):
                st.markdown("An **unripe** bunch marked ripe could be cut too early. A **ripe** bunch "
                            "marked unripe could be left behind. An **overripe** bunch may need "
                            "prompt inspection. A grader should confirm the decision.")
            st.subheader("How we judge success")
            st.markdown("We count correct grades overall, give every grade equal weight in a second "
                        "score, and check how many genuinely ripe examples the model misses.")

        elif page == "Data":
            st.title("What the camera saw")
            counts = data["counts"].set_index("label")
            for col, title, value in zip(st.columns(3), ["Original photos", "Duplicates removed", "Photos kept"],
                                         [counts.Original.sum(), (counts.Original - counts.Kept).sum(),
                                          counts.Kept.sum()]):
                col.metric(title, f"{value:,}")
            st.markdown(f"Each [Kaggle photo]({SOURCE}) has one grade, even if it shows several "
                        "bunches. The unripe class lost the most duplicates. We kept similar views "
                        "together when setting aside photos for testing.")
            grade = choice("Explore a grade", list(LABELS), "Ripe", "grade")
            ids = samples[grade]
            gallery(ids, [f"{grade} · {i}" for i in ids])
            st.caption(f"{counts.loc[grade, 'Kept']} unique photos in this grade. These examples come from development data.")
            chart("balance", "Counts fell from 460 each to 341 unripe, 441 ripe and 440 overripe.")
            chart("brightness", "Photos with similar brightness can have different ripeness grades.")

        elif page == "Models":
            st.title("How often did each model get it right?")
            st.table(summary(scores), hide_index=True, alt="The tuned network leads on both validation and test scores.")
            st.caption("Validation shows the mean ± standard deviation across five splits. "
                       "Accuracy counts correct grades. Macro-F1 balances missed and false calls "
                       "and gives each grade equal weight. A perfect score is 1.")
            st.markdown("Colour features made the biggest difference. With the same colour information, "
                        "the tuned network got **five more photos right** than logistic regression. "
                        "A small lead on one test set may change in the field.")
            model = choice("Inspect test errors", scores.index.tolist(), "Tuned dense", "model")
            part = test[test.model == model]
            errors = part[part.label != part.predicted]
            left, right = st.columns([3, 2], vertical_alignment="center")
            with left:
                chart(model.replace(" ", "_"), f"{model} test counts. The diagonal gives correct predictions.")
            with right:
                st.metric("Incorrect grades", f"{len(errors)} / {len(part)}")
                st.metric("Ripe photos identified", f"{scores.loc[model, 'test_ripe']:.1%}")
                st.caption("Read across each row to see where a grade was confused with another.")
            st.subheader("Where the model went wrong")
            st.caption("Dataset grade → model prediction. These are the first errors in the test file.")
            gallery(errors.id.head(6).tolist(), [f"{x.label} → {x.predicted}" for x in errors.head(6).itertuples()])

        elif page == "Diagnosis":
            st.title("When extra practice stops helping")
            stage = choice("Training run", ["Initial", "Tuned"], "Initial", "stage")
            if stage == "Initial":
                st.markdown("The initial network memorised its training photos. Its error on "
                            "unseen validation images began to rise after the seventh pass, even "
                            "as training error fell. This is **overfitting**.")
                chart("before", "Training loss falls to 0.01 while validation loss rises to 0.89.")
            else:
                st.markdown("We switched to colour and texture features, increased the hidden layer "
                            "from 64 to 96 units, limited large weights and stopped at pass 17. "
                            "That is where this setting had the lowest average validation loss.")
                chart("after", "The tuned network reaches its lowest validation loss at epoch 17.")
            st.caption("Each epoch is one pass through training photos. Lower loss means fewer costly "
                       "mistakes, especially confident ones. Higher accuracy means more correct grades.")
            st.table(summary(scores.loc[["Initial dense", "Tuned dense"]]), hide_index=True,
                     alt="Test accuracy rose from 78.0% to 92.7% after the combined changes.")

        elif page == "Insights":
            st.title("The camera groups photos by light")
            st.markdown("We hid the grades and grouped images by visual similarity. The strongest "
                        "pattern in the pixels closely tracks brightness. Each group still mixes grades.")
            k = choice("Number of visual groups", [2, 3, 4], 3, "clusters")
            chart(f"pca{k}", f"Two pixel directions show {k} clusters, derived without labels.")
            st.caption("Each point represents one development photo. The two axes summarise 63.9% "
                       "of the differences in pixel values. Grouping uses the first ten directions.")
            pca = data["pca"]
            groups = pd.crosstab(pca[f"k{k}"], pca.label).loc[:, list(LABELS)]
            groups.index.name = "Group"
            groups["Mean brightness"] = pca.groupby(f"k{k}").brightness.mean().map("{:.0%}".format)
            st.table(groups, alt="Every visual group contains examples of all three grades.")
            chart(f"centres{k}", f"Four typical examples near the centre of each of {k} groups.")
            st.markdown("**Field check**  ·  Photograph each grade in shade and direct light, "
                        "both on the tree and on the ground. Check accuracy in each condition.")

        elif page == "Recommendation":
            st.title("Keep a grader in the decision")
            st.markdown(f"The network got **{correct} of {len(net)}** test photos right but missed "
                        f"**{missed} of {len(ripe)} ripe** examples. KLK should trial it as a second "
                        "opinion. Have a trained grader confirm every harvest decision.")
            st.markdown("Test on new estates, cameras and lighting. Record grading mistakes and "
                        "inspection time alongside manual decisions before considering wider use.")
        if page in ("Recommendation", PHOTO):
            if page == PHOTO:
                st.title("Try a fruit bunch photo")
                st.markdown("See how the trained model grades one oil palm bunch. A field grader "
                            "should always confirm the result before harvesting.")
            else:
                st.subheader("Try a fruit bunch photo")
            uploaded = st.file_uploader("Upload a clear photo of one bunch", type=["png", "jpg", "jpeg"],
                                        max_upload_size=12, key="photo")
            if uploaded is None:
                st.caption("Or choose a development photo to see how the saved network works.")
                demo = choice("Sample grade", list(LABELS), "Ripe", "demo")
                source = OUT / "photos" / f"{samples[demo][0]}.png"
            else:
                source = uploaded
            try:
                bundle = load_model((OUT / "network.joblib").stat().st_mtime_ns)
                with Image.open(source) as photo:
                    probs = predict(bundle, photo)
                    preview = prepare(photo)
            except (OSError, ValueError, SyntaxError, Image.DecompressionBombError):
                st.error("This photo could not be read. Choose a valid JPEG or PNG under 40 megapixels.")
            else:
                a, b = st.columns([2, 3], vertical_alignment="center")
                a.image(preview, width="stretch", alt="Photo being graded, resized to the network's square view.")
                with b:
                    st.metric("Predicted grade", LABELS[int(probs.argmax())])
                    for label, prob in zip(LABELS, probs):
                        st.progress(float(prob), text=f"{label} · {prob:.1%}")
                st.caption("These confidence scores are uncalibrated. The model always chooses one "
                           "of three grades, even for an unrelated image. Confirm the grade in person.")
