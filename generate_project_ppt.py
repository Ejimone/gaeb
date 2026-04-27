from __future__ import annotations

from datetime import date
from pathlib import Path

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN
from pptx.util import Inches, Pt

from train_iris_model import DATASET_PATH, load_dataset, train_and_evaluate


PPT_FILENAME = "Iris_ML_Project_Presentation.pptx"


def style_title(shape) -> None:
    paragraph = shape.text_frame.paragraphs[0]
    paragraph.font.bold = True
    paragraph.font.size = Pt(38)
    paragraph.font.color.rgb = RGBColor(24, 36, 54)


def style_subtitle(shape) -> None:
    paragraph = shape.text_frame.paragraphs[0]
    paragraph.font.size = Pt(18)
    paragraph.font.color.rgb = RGBColor(70, 70, 70)


def add_title_slide(prs: Presentation) -> None:
    slide = prs.slides.add_slide(prs.slide_layouts[0])
    slide.shapes.title.text = "Iris Flower Classification Project"
    style_title(slide.shapes.title)

    subtitle = slide.placeholders[1]
    subtitle.text = (
        "Machine Learning Model Comparison\n"
    )
    style_subtitle(subtitle)


def add_bullet_slide(
    prs: Presentation,
    title: str,
    bullets: list[str],
    intro: str | None = None,
) -> None:
    slide = prs.slides.add_slide(prs.slide_layouts[1])
    slide.shapes.title.text = title

    body = slide.shapes.placeholders[1].text_frame
    body.clear()

    if intro:
        intro_paragraph = body.paragraphs[0]
        intro_paragraph.text = intro
        intro_paragraph.font.size = Pt(20)
        intro_paragraph.font.bold = True
        intro_paragraph.space_after = Pt(8)

    for index, bullet in enumerate(bullets):
        paragraph = body.add_paragraph() if (intro or index > 0) else body.paragraphs[0]
        paragraph.text = bullet
        paragraph.level = 0
        paragraph.font.size = Pt(18)


def add_model_comparison_slide(prs: Presentation, model_scores: list[tuple[str, float]]) -> None:
    slide = prs.slides.add_slide(prs.slide_layouts[5])
    slide.shapes.title.text = "Model Accuracy Comparison"

    rows = len(model_scores) + 1
    cols = 2
    table_shape = slide.shapes.add_table(rows, cols, Inches(1.0), Inches(1.7), Inches(8.5), Inches(3.2))
    table = table_shape.table

    table.columns[0].width = Inches(5.3)
    table.columns[1].width = Inches(3.2)

    table.cell(0, 0).text = "Algorithm"
    table.cell(0, 1).text = "Accuracy"

    for row_idx, (name, score) in enumerate(model_scores, start=1):
        table.cell(row_idx, 0).text = name
        table.cell(row_idx, 1).text = f"{score:.4f}"

    for row_idx in range(rows):
        for col_idx in range(cols):
            cell = table.cell(row_idx, col_idx)
            paragraph = cell.text_frame.paragraphs[0]
            paragraph.font.size = Pt(16)
            paragraph.alignment = PP_ALIGN.CENTER if col_idx == 1 else PP_ALIGN.LEFT
            if row_idx == 0:
                paragraph.font.bold = True


def add_image_slide(prs: Presentation, title: str, image_path: Path, caption: str) -> None:
    slide = prs.slides.add_slide(prs.slide_layouts[5])
    slide.shapes.title.text = title

    if image_path.exists():
        slide.shapes.add_picture(str(image_path), Inches(0.7), Inches(1.2), width=Inches(8.6))
    else:
        textbox = slide.shapes.add_textbox(Inches(1.0), Inches(2.4), Inches(8.0), Inches(1.0))
        textbox.text_frame.text = f"Image not found: {image_path}"

    caption_box = slide.shapes.add_textbox(Inches(0.8), Inches(6.7), Inches(8.8), Inches(0.5))
    caption_paragraph = caption_box.text_frame.paragraphs[0]
    caption_paragraph.text = caption
    caption_paragraph.font.size = Pt(14)
    caption_paragraph.font.color.rgb = RGBColor(90, 90, 90)


def main() -> None:
    root = Path(__file__).resolve().parent

    dataframe = load_dataset()
    (
        evaluations,
        best_model_name,
        confusion_plot_path,
        feature_importance_path,
        model_path,
    ) = train_and_evaluate(dataframe)

    model_scores = sorted(
        ((name, result.accuracy) for name, result in evaluations.items()),
        key=lambda item: item[1],
        reverse=True,
    )

    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)

    add_title_slide(prs)
    add_bullet_slide(
        prs,
        "Project Objective",
        [
            "Build a robust classifier for Iris flower species prediction.",
            "Compare multiple ML algorithms on the same train/test split.",
            "Generate visual evidence and save a reusable best model artifact.",
        ],
    )

    class_counts = dataframe["species"].value_counts().to_dict()
    add_bullet_slide(
        prs,
        "Dataset Overview",
        [
            f"Source file: {DATASET_PATH}",
            f"Total records: {len(dataframe)}",
            "Features: sepal_length, sepal_width, petal_length, petal_width",
            f"Class distribution: setosa={class_counts.get('setosa', 0)}, "
            f"versicolor={class_counts.get('versicolor', 0)}, "
            f"virginica={class_counts.get('virginica', 0)}",
        ],
    )

    add_bullet_slide(
        prs,
        "Methodology",
        [
            "Split data into 80% train and 20% test with stratification.",
            "Train three models: Logistic Regression, SVM, and Random Forest.",
            "Evaluate with accuracy and full classification reports.",
            "Select the best model and serialize it for reuse.",
        ],
    )

    add_model_comparison_slide(prs, model_scores)

    add_bullet_slide(
        prs,
        "Best Model and Artifact",
        [
            f"Best model from evaluation: {best_model_name}",
            f"Best accuracy: {model_scores[0][1]:.4f}",
            f"Serialized model file: {model_path}",
            "Serialized payload includes model, feature columns, and target metadata.",
        ],
    )

    add_image_slide(
        prs,
        "Confusion Matrices",
        root / confusion_plot_path,
        "Comparison across Logistic Regression, SVM, and Random Forest.",
    )
    add_image_slide(
        prs,
        "Random Forest Feature Importance",
        root / feature_importance_path,
        "Relative contribution of each feature to Random Forest predictions.",
    )

    add_bullet_slide(
        prs,
        "How to Reproduce",
        [
            "Run: /Users/gaeb/.venv/bin/python train_iris_model.py --open-images",
            "Run: /Users/gaeb/.venv/bin/python generate_project_ppt.py",
            "Artifacts are created in the artifacts folder.",
        ],
    )

    add_bullet_slide(
        prs,
        "Conclusion",
        [
            "The SVM model produced the highest accuracy on the test split.",
            "Visuals support model behavior and feature interpretation.",
            "The workflow is reproducible and ready for extension to larger datasets.",
        ],
        intro="Thank you.",
    )

    output_path = root / PPT_FILENAME
    prs.save(output_path)


if __name__ == "__main__":
    main()
