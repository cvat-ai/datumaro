# Copyright (C) 2024-2026 CVAT.ai Corporation
#
# SPDX-License-Identifier: MIT

import os
import os.path as osp
import pickle  # nosec - disable B403:import_pickle check
import random
import shutil

import numpy as np
import pytest
import yaml
from PIL import ExifTags
from PIL import Image as PILImage
from PIL import ImageDraw

from datumaro.components.annotation import (
    AnnotationType,
    Bbox,
    Label,
    LabelCategories,
    Mask,
    Points,
    PointsCategories,
    Polygon,
    Skeleton,
)
from datumaro.components.dataset import Dataset, StreamDataset
from datumaro.components.dataset_base import DatasetItem
from datumaro.components.environment import Environment
from datumaro.components.errors import (
    AnnotationImportError,
    DatasetExportError,
    DatasetImportError,
    DatasetNotFoundError,
    InvalidAnnotationError,
    UndeclaredLabelError,
)
from datumaro.components.format_detection import FormatDetectionContext, FormatRequirementsUnmet
from datumaro.components.media import Image
from datumaro.plugins.data_formats.yolo.base import (
    YoloBase,
    YoloUltralyticsClassificationBase,
    YoloUltralyticsDetectionBase,
    YoloUltralyticsOrientedBoxesBase,
    YoloUltralyticsPoseBase,
    YoloUltralyticsSegmentationBase,
)
from datumaro.plugins.data_formats.yolo.exporter import (
    YoloExporter,
    YoloUltralyticsClassificationExporter,
    YoloUltralyticsDetectionExporter,
    YoloUltralyticsOrientedBoxesExporter,
    YoloUltralyticsPoseExporter,
    YoloUltralyticsSegmentationExporter,
)
from datumaro.plugins.data_formats.yolo.importer import (
    YoloImporter,
    YoloUltralyticsClassificationImporter,
    YoloUltralyticsDetectionImporter,
    YoloUltralyticsOrientedBoxesImporter,
    YoloUltralyticsPoseImporter,
    YoloUltralyticsSegmentationImporter,
)
from datumaro.util.definitions import DEFAULT_SUBSET_NAME
from datumaro.util.image import IMAGE_COLOR_CHANNEL, ImageBackend, decode_image_context, save_image

from tests.requirements import Requirements, mark_requirement
from tests.utils.assets import get_test_asset_path
from tests.utils.test_utils import compare_annotations, compare_datasets, compare_datasets_strict


@pytest.fixture(params=ImageBackend)
def image_backend(request):
    with decode_image_context(request.param, IMAGE_COLOR_CHANNEL.get()):
        yield


@pytest.fixture(autouse=True)
def seed_random():
    random.seed(1234)


def randint(a, b):
    return random.randint(a, b)  # nosec B311 NOSONAR


class CompareDatasetMixin:
    @pytest.fixture(autouse=True)
    def setup(self, helper_tc):
        self.helper_tc = helper_tc

    def compare_datasets(self, expected, actual, **kwargs):
        compare_datasets(self.helper_tc, expected, actual, **kwargs)


class CompareDatasetsRotationMixin(CompareDatasetMixin):
    def compare_datasets(self, expected, actual, **kwargs):
        def compare_rotated_annotations(expected: Bbox, actual: Bbox, ignored_attrs=None):
            if expected.type != AnnotationType.bbox or actual.type != AnnotationType.bbox:
                return compare_annotations(expected, actual, ignored_attrs=ignored_attrs)

            ignored_attrs = (ignored_attrs or []) + ["rotation"]
            rotation_diff = expected.attributes.get("rotation", 0) - actual.attributes.get(
                "rotation", 0
            )
            rotation_diff %= 360
            rotation_diff = min(rotation_diff, 360 - rotation_diff)
            assert rotation_diff < 0.01
            return compare_annotations(expected, actual, ignored_attrs=ignored_attrs)

        compare_datasets(
            self.helper_tc,
            expected,
            actual,
            **kwargs,
            compare_annotations_function=compare_rotated_annotations,
        )


class YoloExporterTest(CompareDatasetMixin):
    CONVERTER = YoloExporter
    IMPORTER = YoloImporter

    def _generate_random_bbox(self, n_of_labels=10, label=None, **kwargs):
        return Bbox(
            x=randint(0, 4),
            y=randint(0, 4),
            w=randint(1, 4),
            h=randint(1, 4),
            label=label if label is not None else randint(0, n_of_labels - 1),
            attributes=kwargs,
        )

    def _generate_random_annotation(self, n_of_labels=10, label=None):
        return self._generate_random_bbox(n_of_labels=n_of_labels, label=label)

    @staticmethod
    def _make_image_path(test_dir: str, subset_name: str, image_id: str):
        return osp.join(test_dir, f"obj_{subset_name}_data", image_id)

    def _generate_random_dataset(self, recipes, n_of_labels=10):
        items = [
            DatasetItem(
                id=recipe.get("id", index + 1),
                subset=recipe.get("subset", "train"),
                media=recipe.get(
                    "media",
                    Image.from_numpy(data=np.ones((randint(8, 10), randint(8, 10), 3))),
                ),
                annotations=[
                    self._generate_random_annotation(n_of_labels=n_of_labels)
                    for _ in range(recipe.get("annotations", 1))
                ],
            )
            for index, recipe in enumerate(recipes)
        ]
        return Dataset.from_iterable(
            items,
            categories=["label_" + str(i) for i in range(n_of_labels)],
        )

    @mark_requirement(Requirements.DATUM_GENERAL_REQ)
    @pytest.mark.parametrize("stream", [True, False])
    def test_can_save_and_load(self, test_dir, stream):
        source_dataset = self._generate_random_dataset(
            [
                {"annotations": 2},
                {"annotations": 3},
                {"annotations": 4},
            ]
        )

        self.CONVERTER.convert(source_dataset, test_dir, save_media=True, stream=stream)
        dataset_cls = StreamDataset if stream else Dataset
        parsed_dataset = dataset_cls.import_from(test_dir, self.IMPORTER.NAME)

        self.compare_datasets(source_dataset, parsed_dataset)

    def test_merges_default_subset_to_train_if_exists(self, test_dir):
        source_dataset = self._generate_random_dataset(
            [
                {"subset": DEFAULT_SUBSET_NAME},
                {"subset": "Train"},
            ]
        )
        expected_dataset = source_dataset.from_iterable(
            [item.wrap(subset="Train") for item in source_dataset],
            categories=source_dataset.categories(),
        )

        self.CONVERTER.convert(source_dataset, test_dir, save_media=True)
        parsed_dataset = Dataset.import_from(test_dir, self.IMPORTER.NAME)

        self.compare_datasets(expected_dataset, parsed_dataset)

    @mark_requirement(Requirements.DATUM_GENERAL_REQ)
    def test_can_save_dataset_with_image_info(self, test_dir):
        source_dataset = self._generate_random_dataset(
            [
                {
                    "annotations": 2,
                    "media": Image.from_file(path="1.jpg", size=(10, 15)),
                },
            ]
        )

        self.CONVERTER.convert(source_dataset, test_dir)
        os.makedirs(osp.join(test_dir, "train", "label_0"), exist_ok=True)
        save_image(
            self._make_image_path(test_dir, "train", f"{list(source_dataset)[0].id}.jpg"),
            np.ones((10, 15, 3)),
        )  # put the image for dataset
        parsed_dataset = Dataset.import_from(test_dir, self.IMPORTER.NAME)

        self.compare_datasets(source_dataset, parsed_dataset)

    @mark_requirement(Requirements.DATUM_GENERAL_REQ)
    def test_can_load_dataset_with_exact_image_info(self, test_dir):
        source_dataset = self._generate_random_dataset(
            [
                {
                    "annotations": 2,
                    "media": Image.from_file(path="1.jpg", size=(10, 15)),
                },
            ]
        )

        self.CONVERTER.convert(source_dataset, test_dir)

        image_folder = osp.join(test_dir, "images")
        if osp.exists(image_folder):
            shutil.rmtree(osp.join(test_dir, "images"))

        parsed_dataset = Dataset.import_from(
            test_dir, self.IMPORTER.NAME, image_info={list(source_dataset)[0].id: (10, 15)}
        )
        self.compare_datasets(source_dataset, parsed_dataset)

    @mark_requirement(Requirements.DATUM_GENERAL_REQ)
    def test_can_save_dataset_with_cyrillic_and_spaces_in_filename(self, test_dir):
        source_dataset = self._generate_random_dataset(
            [
                {
                    "id": "кириллица с пробелом",
                    "annotations": 2,
                },
            ]
        )

        self.CONVERTER.convert(source_dataset, test_dir, save_media=True)
        parsed_dataset = Dataset.import_from(test_dir, self.IMPORTER.NAME)
        self.compare_datasets(source_dataset, parsed_dataset, require_media=True)

    @mark_requirement(Requirements.DATUM_GENERAL_REQ)
    @pytest.mark.parametrize("save_media", [True, False])
    def test_relative_paths(self, save_media, test_dir):
        source_dataset = Dataset.from_iterable(
            [
                DatasetItem(
                    id="1", subset="train", media=Image.from_numpy(data=np.ones((4, 2, 3)))
                ),
                DatasetItem(
                    id="subdir1/1", subset="train", media=Image.from_numpy(data=np.ones((2, 6, 3)))
                ),
                DatasetItem(
                    id="subdir2/1", subset="train", media=Image.from_numpy(data=np.ones((5, 4, 3)))
                ),
            ],
            categories=[],
        )

        self.CONVERTER.convert(source_dataset, test_dir, save_media=save_media)
        parsed_dataset = Dataset.import_from(test_dir, self.IMPORTER.NAME)
        self.compare_datasets(source_dataset, parsed_dataset)

    @mark_requirement(Requirements.DATUM_GENERAL_REQ)
    def test_can_save_and_load_image_with_arbitrary_extension(self, test_dir):
        dataset = Dataset.from_iterable(
            [
                DatasetItem(
                    "q/1",
                    subset="train",
                    media=Image.from_numpy(data=np.zeros((4, 3, 3)), ext=".JPEG"),
                ),
                DatasetItem(
                    "a/b/c/2",
                    subset="valid",
                    media=Image.from_numpy(data=np.zeros((3, 4, 3)), ext=".bmp"),
                ),
            ],
            categories=[],
        )

        self.CONVERTER.convert(dataset, test_dir, save_media=True)
        parsed_dataset = Dataset.import_from(test_dir, self.IMPORTER.NAME)
        self.compare_datasets(dataset, parsed_dataset, require_media=True)

    @mark_requirement(Requirements.DATUM_GENERAL_REQ)
    def test_inplace_save_writes_only_updated_data(self, test_dir):
        expected = Dataset.from_iterable(
            [
                DatasetItem(1, subset="train", media=Image.from_numpy(data=np.ones((2, 4, 3)))),
                DatasetItem(2, subset="train", media=Image.from_numpy(data=np.ones((3, 2, 3)))),
            ],
            categories=[],
        )

        dataset = Dataset.from_iterable(
            [
                DatasetItem(1, subset="train", media=Image.from_numpy(data=np.ones((2, 4, 3)))),
                DatasetItem(2, subset="train", media=Image.from_file(path="2.jpg", size=(3, 2))),
                DatasetItem(3, subset="valid", media=Image.from_numpy(data=np.ones((2, 2, 3)))),
            ],
            categories=[],
        )
        dataset.export(test_dir, self.CONVERTER.NAME, save_media=True)

        dataset.put(DatasetItem(2, subset="train", media=Image.from_numpy(data=np.ones((3, 2, 3)))))
        dataset.remove(3, "valid")
        dataset.save(save_media=True)

        self._check_inplace_save_writes_only_updated_data(test_dir, expected)

    def _check_inplace_save_writes_only_updated_data(self, test_dir, expected):
        assert set(os.listdir(osp.join(test_dir, "obj_train_data"))) == {
            "1.txt",
            "2.txt",
            "1.jpg",
            "2.jpg",
        }
        assert set(os.listdir(osp.join(test_dir, "obj_valid_data"))) == set()
        self.compare_datasets(
            expected,
            Dataset.import_from(test_dir, "yolo"),
            require_media=True,
        )

    @mark_requirement(Requirements.DATUM_GENERAL_REQ)
    def test_can_save_and_load_with_meta_file(self, test_dir):
        source_dataset = self._generate_random_dataset(
            [
                {"annotations": 2},
                {"annotations": 3},
                {"annotations": 4},
            ]
        )

        self.CONVERTER.convert(source_dataset, test_dir, save_media=True, save_dataset_meta=True)
        parsed_dataset = Dataset.import_from(test_dir, self.IMPORTER.NAME)

        assert osp.isfile(osp.join(test_dir, "dataset_meta.json"))
        self.compare_datasets(source_dataset, parsed_dataset)

    @mark_requirement(Requirements.DATUM_565)
    def test_can_save_and_load_with_custom_subset_name(self, test_dir):
        source_dataset = self._generate_random_dataset(
            [
                {"annotations": 2, "subset": "anything", "id": 3},
            ]
        )

        self.CONVERTER.convert(source_dataset, test_dir, save_media=True)
        parsed_dataset = Dataset.import_from(test_dir, self.IMPORTER.NAME)

        self.compare_datasets(source_dataset, parsed_dataset)

    @mark_requirement(Requirements.DATUM_565)
    @pytest.mark.parametrize("subset", ["backup", "classes"])
    def test_cant_save_with_reserved_subset_name(self, test_dir, subset):
        self._check_cant_save_with_reserved_subset_name(test_dir, subset)

    def _check_cant_save_with_reserved_subset_name(self, test_dir, subset):
        dataset = Dataset.from_iterable(
            [
                DatasetItem(
                    id=3,
                    subset=subset,
                    media=Image.from_numpy(data=np.ones((8, 8, 3))),
                ),
            ],
            categories=["a"],
        )

        with pytest.raises(DatasetExportError, match=f"Can't export '{subset}' subset"):
            self.CONVERTER.convert(dataset, test_dir)

    @mark_requirement(Requirements.DATUM_609)
    def test_can_save_and_load_without_path_prefix(self, test_dir):
        source_dataset = self._generate_random_dataset(
            [
                {"subset": "valid", "id": 3},
            ],
            n_of_labels=2,
        )

        self.CONVERTER.convert(source_dataset, test_dir, save_media=True, add_path_prefix=False)
        parsed_dataset = Dataset.import_from(test_dir, self.IMPORTER.NAME)

        with open(osp.join(test_dir, "obj.data"), "r") as f:
            lines = f.readlines()
            assert "valid = valid.txt\n" in lines

        with open(osp.join(test_dir, "valid.txt"), "r") as f:
            lines = f.readlines()
            assert "obj_valid_data/3.jpg\n" in lines

        self.compare_datasets(source_dataset, parsed_dataset)

    @mark_requirement(Requirements.DATUM_ERROR_REPORTING)
    def test_export_rotated_bbox(self, test_dir):
        expected_dataset = Dataset.from_iterable(
            [
                DatasetItem(
                    id=3,
                    subset="valid",
                    media=Image.from_numpy(data=np.ones((8, 8, 3))),
                    annotations=[
                        self._generate_random_bbox(n_of_labels=2),
                        self._generate_random_bbox(n_of_labels=2),
                    ],
                ),
            ],
            categories=["a", "b"],
        )
        source_dataset = Dataset.from_iterable(
            [
                DatasetItem(
                    id=3,
                    subset="valid",
                    media=Image.from_numpy(data=np.ones((8, 8, 3))),
                    annotations=list(expected_dataset)[0].annotations
                    + [
                        self._generate_random_bbox(n_of_labels=2, rotation=30.0),
                    ],
                ),
            ],
            categories=["a", "b"],
        )
        source_dataset.export(test_dir, self.CONVERTER.NAME, save_media=True)
        parsed_dataset = Dataset.import_from(test_dir, self.IMPORTER.NAME)
        self.compare_datasets(expected_dataset, parsed_dataset)


class YoloUltralyticsDetectionExporterTest(YoloExporterTest):
    CONVERTER = YoloUltralyticsDetectionExporter
    IMPORTER = YoloUltralyticsDetectionImporter

    @staticmethod
    def _make_image_path(test_dir: str, subset_name: str, image_id: str):
        return osp.join(test_dir, "images", subset_name, image_id)

    @mark_requirement(Requirements.DATUM_565)
    @pytest.mark.parametrize("subset", ["backup", "classes", "path", "names"])
    def test_cant_save_with_reserved_subset_name(self, test_dir, subset):
        self._check_cant_save_with_reserved_subset_name(test_dir, subset)

    @mark_requirement(Requirements.DATUM_609)
    def test_can_save_and_load_with_custom_config_file(self, test_dir):
        source_dataset = self._generate_random_dataset(
            [
                {"subset": "valid", "id": 3},
            ],
            n_of_labels=2,
        )
        filename = "custom_config_name.yaml"
        self.CONVERTER.convert(
            source_dataset, test_dir, save_media=True, add_path_prefix=False, config_file=filename
        )
        assert not osp.exists(osp.join(test_dir, "data.yaml"))
        assert osp.isfile(osp.join(test_dir, filename))
        parsed_dataset = Dataset.import_from(test_dir, self.IMPORTER.NAME, config_file=filename)
        self.compare_datasets(source_dataset, parsed_dataset)

    @mark_requirement(Requirements.DATUM_609)
    def test_can_save_and_load_without_path_prefix(self, test_dir):
        source_dataset = self._generate_random_dataset(
            [
                {"subset": "valid", "id": 3},
            ],
            n_of_labels=2,
        )

        self.CONVERTER.convert(source_dataset, test_dir, save_media=True, add_path_prefix=False)
        parsed_dataset = Dataset.import_from(test_dir, self.IMPORTER.NAME)

        with open(osp.join(test_dir, "data.yaml"), "r") as f:
            config = yaml.safe_load(f)
            assert config.get("valid") == "valid.txt"

        with open(osp.join(test_dir, "valid.txt"), "r") as f:
            lines = f.readlines()
            assert "images/valid/3.jpg\n" in lines

        self.compare_datasets(source_dataset, parsed_dataset)

    @mark_requirement(Requirements.DATUM_GENERAL_REQ)
    def test_can_save_without_creating_annotation_file_and_load(self, test_dir):
        categories = self._generate_random_dataset([]).categories()
        source_dataset = Dataset.from_iterable(
            [
                DatasetItem(
                    id=1,
                    subset="train",
                    media=Image.from_numpy(data=np.ones((8, 8, 3))),
                    annotations=[
                        # Mask annotation is not supported by yolo8 formats, so should be omitted
                        Mask(np.array([[0, 1, 1, 1, 0]]), label=0),
                    ],
                )
            ],
            categories=categories,
        )
        expected_dataset = Dataset.from_iterable(
            [
                DatasetItem(
                    id=1,
                    subset="train",
                    media=Image.from_numpy(data=np.ones((8, 8, 3))),
                )
            ],
            categories=categories,
        )
        self.CONVERTER.convert(source_dataset, test_dir, save_media=True)
        assert os.listdir(osp.join(test_dir, "labels", "train")) == []
        parsed_dataset = Dataset.import_from(test_dir, self.IMPORTER.NAME)
        self.compare_datasets(expected_dataset, parsed_dataset)

    def _check_inplace_save_writes_only_updated_data(self, test_dir, expected):
        assert set(os.listdir(osp.join(test_dir, "images", "train"))) == {
            "1.jpg",
            "2.jpg",
        }
        assert set(os.listdir(osp.join(test_dir, "labels", "train"))) == set()
        assert set(os.listdir(osp.join(test_dir, "images", "valid"))) == set()
        assert set(os.listdir(osp.join(test_dir, "labels", "valid"))) == set()
        self.compare_datasets(
            expected,
            Dataset.import_from(test_dir, self.IMPORTER.NAME),
            require_media=True,
        )

    def test_does_not_save_skeleton_sublabels(self, test_dir):
        anno1 = self._generate_random_annotation(label=1)
        anno3 = self._generate_random_annotation(label=3)

        source_dataset = Dataset.from_iterable(
            [
                DatasetItem(
                    id=3,
                    subset="valid",
                    media=Image.from_numpy(data=np.ones((8, 8, 3))),
                    annotations=[anno1, anno3],
                ),
            ],
            categories={
                AnnotationType.label: LabelCategories.from_iterable(
                    [
                        "label_wo_parent",
                        "skeleton_label",
                        ("child_label_1", "skeleton_label"),
                        "another_label_wo_parent",
                        ("child_label_2", "skeleton_label"),
                        ("child_label_3", "skeleton_label"),
                        "one_more_label_wo_parent",
                        "not_skeleton_parent",
                        ("child_label_4", "not_skeleton_parent"),
                    ]
                ),
                AnnotationType.points: PointsCategories.from_iterable(
                    [
                        (1, ["child_label_1", "child_label_2", "child_label_3"], {(0, 1)}),
                    ],
                ),
            },
        )
        self.CONVERTER.convert(source_dataset, test_dir, save_media=True)
        with open(osp.join(test_dir, "data.yaml"), "r") as f:
            config = yaml.safe_load(f)
            assert config["names"] == {
                0: "label_wo_parent",
                1: "skeleton_label",
                2: "another_label_wo_parent",
                3: "one_more_label_wo_parent",
                4: "not_skeleton_parent",
                5: "child_label_4",
            }
        anno3.label = 2
        expected_dataset = Dataset.from_iterable(
            [
                DatasetItem(
                    id=3,
                    subset="valid",
                    media=Image.from_numpy(data=np.ones((8, 8, 3))),
                    annotations=[anno1, anno3],
                ),
            ],
            categories=[
                "label_wo_parent",
                "skeleton_label",
                "another_label_wo_parent",
                "one_more_label_wo_parent",
                "not_skeleton_parent",
                "child_label_4",
            ],
        )
        parsed_dataset = Dataset.import_from(test_dir, self.IMPORTER.NAME)
        self.compare_datasets(expected_dataset, parsed_dataset)

    @pytest.mark.parametrize("write_track_id", [True, False])
    def test_write_track_id_parameter(self, test_dir, write_track_id):
        dataset_without_tracks = self._generate_random_dataset(
            recipes=[{"annotations": 2}, {"annotations": 3}]
        )
        items = list(dataset_without_tracks)
        dataset_with_track = Dataset.from_iterable(
            [
                items[0].wrap(
                    annotations=[
                        items[0]
                        .annotations[0]
                        .wrap(
                            attributes=dict(items[0].annotations[0].attributes, track_id=77),
                        ),
                        items[0].annotations[1],
                    ]
                ),
                items[1],
            ],
            categories=dataset_without_tracks.categories(),
        )

        expected_dataset = dataset_with_track if write_track_id else dataset_without_tracks
        self.CONVERTER.convert(
            dataset_with_track, test_dir, save_media=True, write_track_id=write_track_id
        )

        if write_track_id:
            with open(osp.join(test_dir, "labels", "train", "1.txt"), "r") as f:
                assert f.readlines()[0].strip().endswith(" 77")

        parsed_dataset = Dataset.import_from(test_dir, self.IMPORTER.NAME)
        self.compare_datasets(expected_dataset, parsed_dataset)

    @mark_requirement(Requirements.DATUM_GENERAL_REQ)
    def test_can_load_dataset_with_exact_image_info_folder_in_datayaml(self, test_dir):
        source_dataset = self._generate_random_dataset(
            [
                {
                    "annotations": 2,
                    "media": Image.from_file(path="1.jpg", size=(10, 15)),
                },
            ]
        )

        self.CONVERTER.convert(source_dataset, test_dir)

        image_folder = osp.join(test_dir, "images")
        shutil.rmtree(image_folder)
        os.makedirs(osp.join(image_folder, "train"))

        data_path = osp.join(test_dir, "data.yaml")
        with open(data_path, "r", encoding="utf-8") as f:
            data = yaml.safe_load(f)
        data["train"] = osp.join("images", "train")
        with open(data_path, "w", encoding="utf-8") as f:
            yaml.dump(data, f)

        parsed_dataset = Dataset.import_from(
            test_dir, self.IMPORTER.NAME, image_info={list(source_dataset)[0].id: (10, 15)}
        )
        self.compare_datasets(source_dataset, parsed_dataset)


class YoloUltralyticsSegmentationExporterTest(YoloUltralyticsDetectionExporterTest):
    CONVERTER = YoloUltralyticsSegmentationExporter
    IMPORTER = YoloUltralyticsSegmentationImporter

    def _generate_random_annotation(self, n_of_labels=10, label=None):
        return Polygon(
            points=[randint(0, 6) for _ in range(randint(3, 7) * 2)],
            label=label if label is not None else randint(0, n_of_labels - 1),
        )

    @mark_requirement(Requirements.DATUM_ERROR_REPORTING)
    def test_export_rotated_bbox(self, test_dir):
        pass

    def test_exports_grouped_polygons_as_one_object(self, test_dir):
        # two squares, 10 px apart
        left = [10, 10, 20, 10, 20, 20, 10, 20]
        right = [30, 10, 40, 10, 40, 20, 30, 20]
        annotations = [
            Polygon(points, label=label, group=group, attributes={"track_id": track_id})
            for track_id, (points, label, group) in enumerate(
                [
                    (left, 0, 1),
                    (left, 1, 1),  # same group, but another label
                    (left, 0, 0),  # not grouped
                    (right, 0, 0),
                    (left, 0, 2),  # another group
                    (right, 0, 1),  # the other part of the first one
                ]
            )
        ]
        source_dataset = Dataset.from_iterable(
            [
                DatasetItem(
                    id="a",
                    subset="train",
                    media=Image.from_numpy(data=np.ones((50, 50, 3))),
                    annotations=annotations,
                )
            ],
            categories=["label_0", "label_1"],
        )

        self.CONVERTER.convert(source_dataset, test_dir, write_track_id=True)

        with open(osp.join(test_dir, "labels", "train", "a.txt"), "r") as f:
            lines = [line.split() for line in f]
        assert [(line[0], line[-1]) for line in lines] == [
            ("0", "0"),
            ("1", "1"),
            ("0", "2"),
            ("0", "3"),
            ("0", "4"),
        ]
        assert [len(line) - 2 for line in lines[1:]] == [8] * 4

        outline = np.array(lines[0][1:-1], dtype=float).reshape(-1, 2) * 50
        mask = PILImage.new("L", (50, 50))
        ImageDraw.Draw(mask).polygon([tuple(p) for p in outline.round()], fill=1)
        # both parts are inside, the gap between them is not
        assert [mask.getpixel((x, 15)) for x in (15, 25, 35)] == [1, 0, 1]

    def test_exports_overlapping_grouped_polygons_without_losing_area(self, test_dir):
        # 4 overlapping bars around an empty square
        bars = [(10, 10, 40, 20), (10, 30, 40, 40), (10, 10, 20, 40), (30, 10, 40, 40)]
        source_dataset = Dataset.from_iterable(
            [
                DatasetItem(
                    id="a",
                    subset="train",
                    media=Image.from_numpy(data=np.ones((50, 50, 3))),
                    annotations=[
                        Polygon([x1, y1, x2, y1, x2, y2, x1, y2], label=0, group=1)
                        for x1, y1, x2, y2 in bars
                    ],
                )
            ],
            categories=["label_0"],
        )

        self.CONVERTER.convert(source_dataset, test_dir)

        with open(osp.join(test_dir, "labels", "train", "a.txt"), "r") as f:
            (line,) = f.readlines()
        outline = np.array(line.split()[1:], dtype=float).reshape(-1, 2) * 50
        mask = PILImage.new("L", (50, 50))
        ImageDraw.Draw(mask).polygon([tuple(p) for p in outline.round()], fill=1)
        # the corners, where the bars overlap, are inside, the square in the middle is not
        assert [mask.getpixel(p) for p in ((15, 15), (35, 15), (15, 35), (35, 35))] == [1] * 4
        assert mask.getpixel((25, 25)) == 0


class YoloUltralyticsOrientedBoxesExporterTest(
    CompareDatasetsRotationMixin, YoloUltralyticsDetectionExporterTest
):
    CONVERTER = YoloUltralyticsOrientedBoxesExporter
    IMPORTER = YoloUltralyticsOrientedBoxesImporter

    def _generate_random_annotation(self, n_of_labels=10, label=None):
        return self._generate_random_bbox(
            n_of_labels=n_of_labels, label=label, rotation=randint(10, 350)
        )

    @mark_requirement(Requirements.DATUM_ERROR_REPORTING)
    def test_export_rotated_bbox(self, test_dir):
        source_dataset = Dataset.from_iterable(
            [
                DatasetItem(
                    id=3,
                    subset="valid",
                    media=Image.from_numpy(data=np.ones((8, 8, 3))),
                    annotations=[
                        self._generate_random_bbox(n_of_labels=2, rotation=30.0),
                    ],
                ),
            ],
            categories=["a", "b"],
        )
        source_dataset.export(test_dir, self.CONVERTER.NAME, save_media=True)
        parsed_dataset = Dataset.import_from(test_dir, self.IMPORTER.NAME)
        assert abs(list(parsed_dataset)[0].annotations[0].attributes["rotation"] - 30) < 0.001
        self.compare_datasets(source_dataset, parsed_dataset)


class YoloUltralyticsPoseExporterTest(YoloUltralyticsDetectionExporterTest):
    CONVERTER = YoloUltralyticsPoseExporter
    IMPORTER = YoloUltralyticsPoseImporter

    def _generate_random_skeleton_annotation(self, skeleton_label_to_point_labels, n_of_labels=10):
        label_id = random.choice(list(skeleton_label_to_point_labels.keys()))  # nosec B311 NOSONAR
        return Skeleton(
            [
                Points(
                    [randint(1, 7), randint(1, 7)],
                    [randint(0, 2)],
                    label=label,
                )
                for label in skeleton_label_to_point_labels[label_id]
            ],
            label=label_id,
        )

    def _generate_random_dataset(self, recipes, n_of_labels=10):
        n_of_points_in_skeleton = randint(3, 8)
        labels = [f"skeleton_label_{index}" for index in range(n_of_labels)] + [
            (f"skeleton_label_{parent_index}_point_{point_index}", f"skeleton_label_{parent_index}")
            for parent_index in range(n_of_labels)
            for point_index in range(n_of_points_in_skeleton)
        ]
        skeleton_label_to_point_labels = {
            skeleton_label_id: [
                label_id
                for label_id, label in enumerate(labels)
                if isinstance(label, tuple) and label[1] == f"skeleton_label_{skeleton_label_id}"
            ]
            for skeleton_label_id, skeleton_label in enumerate(labels)
            if isinstance(skeleton_label, str)
        }
        items = [
            DatasetItem(
                id=recipe.get("id", index + 1),
                subset=recipe.get("subset", "train"),
                media=recipe.get(
                    "media",
                    Image.from_numpy(data=np.ones((randint(8, 10), randint(8, 10), 3))),
                ),
                annotations=[
                    self._generate_random_skeleton_annotation(
                        skeleton_label_to_point_labels,
                        n_of_labels=n_of_labels,
                    )
                    for _ in range(recipe.get("annotations", 1))
                ],
            )
            for index, recipe in enumerate(recipes)
        ]

        point_categories = PointsCategories.from_iterable(
            [
                (
                    index,
                    [
                        f"skeleton_label_{index}_point_{point_index}"
                        for point_index in range(n_of_points_in_skeleton)
                    ],
                    set(),
                )
                for index in range(n_of_labels)
            ]
        )

        return Dataset.from_iterable(
            items,
            categories={
                AnnotationType.label: LabelCategories.from_iterable(labels),
                AnnotationType.points: point_categories,
            },
        )

    def test_export_rotated_bbox(self, test_dir):
        pass

    @staticmethod
    def _make_dataset_with_edges_and_point_labels():
        items = [
            DatasetItem(
                id="1",
                subset="train",
                media=Image.from_numpy(data=np.ones((5, 10, 3))),
                annotations=[
                    Skeleton(
                        [
                            Points([1.5, 2.0], [2], label=4),
                            Points([4.5, 4.0], [2], label=5),
                            Points([6.5, 4.0], [2], label=6),
                        ],
                        label=3,
                    ),
                    Skeleton(
                        [
                            Points([1.5, 2.0], [2], label=1),
                            Points([4.5, 4.0], [2], label=2),
                        ],
                        label=0,
                    ),
                ],
            ),
        ]
        return Dataset.from_iterable(
            items,
            categories={
                AnnotationType.label: LabelCategories.from_iterable(
                    [
                        "skeleton_label_1",
                        ("point_label_1", "skeleton_label_1"),
                        ("point_label_2", "skeleton_label_1"),
                        "skeleton_label_2",
                        ("point_label_3", "skeleton_label_2"),
                        ("point_label_4", "skeleton_label_2"),
                        ("point_label_5", "skeleton_label_2"),
                    ]
                ),
                AnnotationType.points: PointsCategories.from_iterable(
                    [
                        (0, ["point_label_1", "point_label_2"], {(0, 1)}),
                        (3, ["point_label_3", "point_label_4", "point_label_5"], {}),
                    ],
                ),
            },
        )

    @mark_requirement(Requirements.DATUM_GENERAL_REQ)
    def test_loses_some_info_on_save_load_without_meta_file(self, test_dir):
        # loses point labels
        # loses edges
        # loses label ids - groups skeleton labels to the start
        # loses info about number of points of skeletons which had less points
        source_dataset = self._make_dataset_with_edges_and_point_labels()
        expected_dataset = Dataset.from_iterable(
            [
                DatasetItem(
                    id="1",
                    subset="train",
                    media=Image.from_numpy(data=np.ones((5, 10, 3))),
                    annotations=[
                        Skeleton(
                            [
                                Points([1.5, 2.0], [2], label=5),
                                Points([4.5, 4.0], [2], label=6),
                                Points([6.5, 4.0], [2], label=7),
                            ],
                            label=1,
                        ),
                        Skeleton(
                            [
                                Points([1.5, 2.0], [2], label=2),
                                Points([4.5, 4.0], [2], label=3),
                                Points([0.0, 0.0], [0], label=4),
                            ],
                            label=0,
                        ),
                    ],
                ),
            ],
            categories={
                AnnotationType.label: LabelCategories.from_iterable(
                    [
                        "skeleton_label_1",
                        "skeleton_label_2",
                        ("skeleton_label_1_point_0", "skeleton_label_1"),
                        ("skeleton_label_1_point_1", "skeleton_label_1"),
                        ("skeleton_label_1_point_2", "skeleton_label_1"),
                        ("skeleton_label_2_point_0", "skeleton_label_2"),
                        ("skeleton_label_2_point_1", "skeleton_label_2"),
                        ("skeleton_label_2_point_2", "skeleton_label_2"),
                    ]
                ),
                AnnotationType.points: PointsCategories.from_iterable(
                    [
                        (
                            0,
                            [
                                "skeleton_label_1_point_0",
                                "skeleton_label_1_point_1",
                                "skeleton_label_1_point_2",
                            ],
                            set(),
                        ),
                        (
                            1,
                            [
                                "skeleton_label_2_point_0",
                                "skeleton_label_2_point_1",
                                "skeleton_label_2_point_2",
                            ],
                            set(),
                        ),
                    ],
                ),
            },
        )
        self.CONVERTER.convert(source_dataset, test_dir, save_media=True)

        # check that annotation with label 3 was saved as 1
        with open(osp.join(test_dir, "labels", "train", "1.txt"), "r") as f:
            assert f.readlines()[0].startswith("1 ")

        parsed_dataset = Dataset.import_from(test_dir, self.IMPORTER.NAME)
        self.compare_datasets(expected_dataset, parsed_dataset)

    @mark_requirement(Requirements.DATUM_GENERAL_REQ)
    def test_can_save_and_load_with_meta_file(self, test_dir):
        source_dataset = self._make_dataset_with_edges_and_point_labels()
        self.CONVERTER.convert(source_dataset, test_dir, save_media=True, save_dataset_meta=True)
        parsed_dataset = Dataset.import_from(test_dir, self.IMPORTER.NAME)
        assert osp.isfile(osp.join(test_dir, "dataset_meta.json"))
        self.compare_datasets(source_dataset, parsed_dataset)

    def test_does_not_save_skeleton_sublabels(self, test_dir):
        # should save only skeleton labels
        source_dataset = Dataset.from_iterable(
            [
                DatasetItem(
                    id="1",
                    subset="train",
                    media=Image.from_numpy(data=np.ones((5, 10, 3))),
                    annotations=[
                        Skeleton(
                            [
                                Points([1.5, 2.0], [2], label=2),
                                Points([4.5, 4.0], [2], label=3),
                            ],
                            label=1,
                        ),
                    ],
                ),
            ],
            categories={
                AnnotationType.label: LabelCategories.from_iterable(
                    [
                        "not_skeleton_label_1",
                        "skeleton",
                        ("skeleton_point_0", "skeleton"),
                        ("skeleton_point_1", "skeleton"),
                        "not_skeleton_label_2",
                    ]
                ),
                AnnotationType.points: PointsCategories.from_iterable(
                    [
                        (1, ["skeleton_point_0", "skeleton_point_1"], set()),
                    ],
                ),
            },
        )
        expected_dataset = Dataset.from_iterable(
            [
                DatasetItem(
                    id="1",
                    subset="train",
                    media=Image.from_numpy(data=np.ones((5, 10, 3))),
                    annotations=[
                        Skeleton(
                            [
                                Points([1.5, 2.0], [2], label=1),
                                Points([4.5, 4.0], [2], label=2),
                            ],
                            label=0,
                        ),
                    ],
                ),
            ],
            categories={
                AnnotationType.label: LabelCategories.from_iterable(
                    [
                        "skeleton",
                        ("skeleton_point_0", "skeleton"),
                        ("skeleton_point_1", "skeleton"),
                    ]
                ),
                AnnotationType.points: PointsCategories.from_iterable(
                    [
                        (0, ["skeleton_point_0", "skeleton_point_1"], set()),
                    ],
                ),
            },
        )
        self.CONVERTER.convert(source_dataset, test_dir, save_media=True)
        with open(osp.join(test_dir, "data.yaml"), "r") as f:
            config = yaml.safe_load(f)
            assert config["names"] == {0: "skeleton"}
        parsed_dataset = Dataset.import_from(test_dir, self.IMPORTER.NAME)
        self.compare_datasets(expected_dataset, parsed_dataset)


class YoloUltralyticsClassificationExporterTest(YoloExporterTest):
    CONVERTER = YoloUltralyticsClassificationExporter
    IMPORTER = YoloUltralyticsClassificationImporter

    @staticmethod
    def _make_image_path(test_dir: str, subset_name: str, image_id: str):
        return osp.join(test_dir, subset_name, image_id)

    def _generate_random_dataset(self, recipes, n_of_labels=10):
        items = [
            DatasetItem(
                id=f'label_{index}/{recipe.get("id", index + 1)}',
                subset=recipe.get("subset", "train"),
                media=recipe.get(
                    "media",
                    Image.from_numpy(data=np.ones((randint(8, 10), randint(8, 10), 3))),
                ),
                annotations=[Label(label=index)],
            )
            for index, recipe in enumerate(recipes)
        ]
        return Dataset.from_iterable(
            items,
            categories=["label_" + str(i) for i in range(len(recipes))],
        )

    @mark_requirement(Requirements.DATUM_GENERAL_REQ)
    @pytest.mark.parametrize("save_media", [True, False])
    def test_relative_paths(self, test_dir, save_media):
        source_dataset = Dataset.from_iterable(
            [
                DatasetItem(
                    id="1", subset="train", media=Image.from_numpy(data=np.ones((4, 2, 3)))
                ),
                DatasetItem(
                    id="2", subset="train", media=Image.from_numpy(data=np.ones((4, 2, 3)))
                ),
                DatasetItem(
                    id="subdir1/1",
                    subset="train",
                    media=Image.from_numpy(data=np.ones((2, 6, 3))),
                    annotations=[Label(label=0)],
                ),
                DatasetItem(
                    id="label_1/1",
                    subset="train",
                    media=Image.from_numpy(data=np.ones((5, 4, 3))),
                    annotations=[Label(label=1)],
                ),
                DatasetItem(
                    id="label_1/subdir2/1",
                    subset="train",
                    media=Image.from_numpy(data=np.ones((6, 5, 3))),
                    annotations=[Label(label=1)],
                ),
            ],
            categories=["label_0", "label_1"],
        )
        self.CONVERTER.convert(source_dataset, test_dir, save_media=save_media)
        parsed_dataset = Dataset.import_from(test_dir, self.IMPORTER.NAME)
        self.compare_datasets(source_dataset, parsed_dataset)

        if save_media:
            # check that relative paths were discarded
            os.remove(osp.join(test_dir, "train", "labels.json"))
            expected_dataset = Dataset.from_iterable(
                [
                    DatasetItem(
                        id="no_label/1",
                        subset="train",
                        media=Image.from_numpy(data=np.ones((4, 2, 3))),
                    ),
                    DatasetItem(
                        id="no_label/2",
                        subset="train",
                        media=Image.from_numpy(data=np.ones((4, 2, 3))),
                    ),
                    DatasetItem(
                        id="label_0/1",
                        subset="train",
                        media=Image.from_numpy(data=np.ones((2, 6, 3))),
                        annotations=[Label(label=0)],
                    ),
                    DatasetItem(
                        id="label_1/1",
                        subset="train",
                        media=Image.from_numpy(data=np.ones((5, 4, 3))),
                        annotations=[Label(label=1)],
                    ),
                    DatasetItem(
                        id="label_1/1.0",
                        subset="train",
                        media=Image.from_numpy(data=np.ones((6, 5, 3))),
                        annotations=[Label(label=1)],
                    ),
                ],
                categories=["label_0", "label_1"],
            )
            parsed_dataset = Dataset.import_from(test_dir, self.IMPORTER.NAME)
            self.compare_datasets(expected_dataset, parsed_dataset)

    @mark_requirement(Requirements.DATUM_GENERAL_REQ)
    def test_can_save_and_load_image_with_arbitrary_extension(self, test_dir):
        dataset = Dataset.from_iterable(
            [
                DatasetItem(
                    "label_0/q/1",
                    subset="train",
                    media=Image.from_numpy(data=np.zeros((4, 3, 3)), ext=".JPEG"),
                    annotations=[Label(label=0)],
                ),
                DatasetItem(
                    "label_0/a/b/c/2",
                    subset="valid",
                    media=Image.from_numpy(data=np.zeros((3, 4, 3)), ext=".bmp"),
                    annotations=[Label(label=0)],
                ),
            ],
            categories=["label_0"],
        )

        self.CONVERTER.convert(dataset, test_dir, save_media=True)
        parsed_dataset = Dataset.import_from(test_dir, self.IMPORTER.NAME)
        self.compare_datasets(dataset, parsed_dataset, require_media=True)

    @mark_requirement(Requirements.DATUM_GENERAL_REQ)
    def test_can_save_and_load_arbitrary_number_of_labels(self, test_dir):
        dataset = Dataset.from_iterable(
            [
                DatasetItem(
                    "1",
                    subset="train",
                    media=Image.from_numpy(data=np.ones((5, 4, 3))),
                    annotations=[Label(label=0), Label(label=1), Label(label=2)],
                ),
                DatasetItem(
                    "2",
                    subset="train",
                    media=Image.from_numpy(data=np.ones((5, 4, 3))),
                    annotations=[],
                ),
            ],
            categories=["label_0", "label_1", "label_2"],
        )

        self.CONVERTER.convert(dataset, test_dir, save_media=True)
        parsed_dataset = Dataset.import_from(test_dir, self.IMPORTER.NAME)
        self.compare_datasets(dataset, parsed_dataset, require_media=True)

    def test_export_rotated_bbox(self):  # pylint: disable=arguments-differ
        pass

    def test_cant_save_with_reserved_subset_name(self):  # pylint: disable=arguments-differ
        pass

    def test_inplace_save_writes_only_updated_data(self):  # pylint: disable=arguments-differ
        pass

    def test_can_save_and_load_without_path_prefix(self):  # pylint: disable=arguments-differ
        pass


class YoloImporterTest(CompareDatasetMixin):
    IMPORTER = YoloImporter
    ASSETS = ["yolo"]

    def test_can_find_sources_in_subfolder(self, test_dir):
        subfolder_path = osp.join(test_dir, "subfolder")
        shutil.copytree(get_test_asset_path("yolo_dataset", self.ASSETS[0]), subfolder_path)
        sources = self.IMPORTER()(test_dir)
        assert len(sources) == 1
        assert subfolder_path in sources[0]["url"]

    def test_can_detect(self):
        dataset_dir = get_test_asset_path("yolo_dataset", "yolo")
        detected_formats = Environment().detect_dataset(dataset_dir)
        assert detected_formats == [self.IMPORTER.NAME]

    @staticmethod
    def _asset_dataset():
        return Dataset.from_iterable(
            [
                DatasetItem(
                    id=1,
                    subset="train",
                    media=Image.from_numpy(data=np.ones((10, 15, 3))),
                    annotations=[
                        Bbox(0, 2, 4, 2, label=2),
                        Bbox(3, 3, 2, 3, label=4),
                    ],
                ),
            ],
            categories=["label_" + str(i) for i in range(10)],
        )

    @mark_requirement(Requirements.DATUM_GENERAL_REQ)
    def test_can_import(self):
        expected_dataset = self._asset_dataset()
        for asset in self.ASSETS:
            dataset_dir = get_test_asset_path("yolo_dataset", asset)
            dataset = Dataset.import_from(dataset_dir, self.IMPORTER.NAME)
            self.compare_datasets(expected_dataset, dataset)

    @mark_requirement(Requirements.DATUM_GENERAL_REQ)
    def test_can_import_with_exif_rotated_images(self, test_dir, image_backend):
        expected_dataset = Dataset.from_iterable(
            [
                DatasetItem(
                    id=1,
                    subset="train",
                    media=Image.from_numpy(data=np.ones((15, 10, 3))),
                    annotations=[
                        Bbox(0, 3, 2.67, 3.0, label=2),
                        Bbox(2, 4.5, 1.33, 4.5, label=4),
                    ],
                ),
            ],
            categories=["label_" + str(i) for i in range(10)],
        )

        dataset_path = osp.join(test_dir, "dataset")
        shutil.copytree(get_test_asset_path("yolo_dataset", "yolo"), dataset_path)

        # Add exif rotation for image
        image_path = osp.join(dataset_path, "obj_train_data", "1.jpg")
        img = PILImage.open(image_path)
        exif = img.getexif()
        exif.update(
            [
                (ExifTags.Base.ResolutionUnit, 3),
                (ExifTags.Base.XResolution, 28.0),
                (ExifTags.Base.YCbCrPositioning, 1),
                (ExifTags.Base.Orientation, 6),
                (ExifTags.Base.YResolution, 28.0),
            ]
        )
        img.save(image_path, exif=exif)

        dataset = Dataset.import_from(dataset_path, "yolo")

        self.compare_datasets(expected_dataset, dataset, require_media=True)

    @mark_requirement(Requirements.DATUM_673)
    def test_can_pickle(self, helper_tc):
        for asset in self.ASSETS:
            dataset_dir = get_test_asset_path("yolo_dataset", asset)
            source = Dataset.import_from(dataset_dir, format=self.IMPORTER.NAME)
            parsed = pickle.loads(pickle.dumps(source))  # nosec
            compare_datasets_strict(helper_tc, source, parsed)


class YoloUltralyticsDetectionImporterTest(YoloImporterTest):
    IMPORTER = YoloUltralyticsDetectionImporter
    ASSETS = [
        "yolo_ultralytics_detection",
        "yolo_ultralytics_detection_reversed_folders",
        "yolo_ultralytics_detection_with_list_of_imgs",
        "yolo_ultralytics_detection_with_subset_txt",
        "yolo_ultralytics_detection_with_list_of_names",
    ]

    def test_can_detect(self):
        for asset in self.ASSETS:
            dataset_dir = get_test_asset_path("yolo_dataset", asset)
            detected_formats = Environment().detect_dataset(dataset_dir)
            assert set(detected_formats) == {
                YoloUltralyticsDetectionImporter.NAME,
                YoloUltralyticsSegmentationImporter.NAME,
                YoloUltralyticsOrientedBoxesImporter.NAME,
            }

    def test_can_detect_and_import_with_any_yaml_as_config(self, test_dir):
        expected_dataset = self._asset_dataset()
        dataset_path = osp.join(test_dir, "dataset")
        shutil.copytree(get_test_asset_path("yolo_dataset", self.ASSETS[0]), dataset_path)
        os.rename(
            osp.join(dataset_path, "data.yaml"), osp.join(dataset_path, "custom_file_name.yaml")
        )

        self.IMPORTER.detect(FormatDetectionContext(dataset_path))
        dataset = Dataset.import_from(dataset_path, self.IMPORTER.NAME)
        self.compare_datasets(expected_dataset, dataset)

    def test_can_detect_and_import_if_multiple_yamls_with_default_among_them(self, test_dir):
        expected_dataset = self._asset_dataset()
        dataset_path = osp.join(test_dir, "dataset")
        shutil.copytree(get_test_asset_path("yolo_dataset", self.ASSETS[0]), dataset_path)
        shutil.copyfile(
            osp.join(dataset_path, "data.yaml"), osp.join(dataset_path, "custom_file_name.yaml")
        )

        self.IMPORTER.detect(FormatDetectionContext(dataset_path))
        dataset = Dataset.import_from(dataset_path, self.IMPORTER.NAME)
        self.compare_datasets(expected_dataset, dataset)

    def test_can_not_detect_or_import_if_multiple_yamls_but_no_default_among_them(self, test_dir):
        dataset_path = osp.join(test_dir, "dataset")
        shutil.copytree(get_test_asset_path("yolo_dataset", self.ASSETS[0]), dataset_path)
        shutil.copyfile(
            osp.join(dataset_path, "data.yaml"),
            osp.join(dataset_path, "custom_file_name1.yaml"),
        )
        os.rename(
            osp.join(dataset_path, "data.yaml"),
            osp.join(dataset_path, "custom_file_name2.yaml"),
        )

        with pytest.raises(FormatRequirementsUnmet):
            self.IMPORTER.detect(FormatDetectionContext(dataset_path))
        with pytest.raises(DatasetNotFoundError):
            Dataset.import_from(dataset_path, self.IMPORTER.NAME)

    def test_can_import_despite_multiple_yamls_if_config_file_provided_as_argument(self, test_dir):
        expected_dataset = self._asset_dataset()
        dataset_path = osp.join(test_dir, "dataset")
        shutil.copytree(get_test_asset_path("yolo_dataset", self.ASSETS[0]), dataset_path)
        shutil.copyfile(
            osp.join(dataset_path, "data.yaml"),
            osp.join(dataset_path, "custom_file_name1.yaml"),
        )
        os.rename(
            osp.join(dataset_path, "data.yaml"),
            osp.join(dataset_path, "custom_file_name2.yaml"),
        )

        dataset = Dataset.import_from(
            dataset_path, self.IMPORTER.NAME, config_file="custom_file_name1.yaml"
        )
        self.compare_datasets(expected_dataset, dataset)

    def test_can_import_if_names_dict_has_non_sequential_keys(self, test_dir):
        if self.IMPORTER.NAME != YoloUltralyticsDetectionImporter.NAME:
            return
        expected_dataset = Dataset.from_iterable(
            [
                DatasetItem(
                    id=1,
                    subset="train",
                    media=Image.from_numpy(data=np.ones((10, 15, 3))),
                    annotations=[
                        Bbox(0, 2, 4, 2, label=2),
                        Bbox(3, 3, 2, 3, label=4),
                        Bbox(3, 3, 2, 3, label=10),
                    ],
                ),
            ],
            categories=["label_" + str(i) for i in range(10)] + ["label_42"],
        )

        dataset_path = osp.join(test_dir, "dataset")
        shutil.copytree(
            get_test_asset_path("yolo_dataset", "yolo_ultralytics_detection"), dataset_path
        )

        with open(osp.join(dataset_path, "data.yaml"), "r+") as f:
            config = yaml.safe_load(f)
            config["names"][42] = "label_42"
            yaml.dump(config, f)

        with open(osp.join(dataset_path, "labels", "train", "1.txt"), "a") as f:
            f.write("42 0.266667 0.450000 0.133333 0.300000")

        self.IMPORTER.detect(FormatDetectionContext(dataset_path))
        dataset = Dataset.import_from(dataset_path, self.IMPORTER.NAME)
        self.compare_datasets(expected_dataset, dataset)

    def test_can_import_with_track_id(self, test_dir):
        track_id = 4

        expected_dataset = self._asset_dataset()
        untracked_anno = list(expected_dataset)[0].annotations[0]
        tracked_anno = untracked_anno.wrap(
            attributes=dict(untracked_anno.attributes, track_id=track_id)
        )
        for item in expected_dataset:
            item.annotations.append(tracked_anno)

        dataset_path = osp.join(test_dir, "dataset")
        shutil.copytree(get_test_asset_path("yolo_dataset", self.ASSETS[0]), dataset_path)

        labels_path = osp.join(dataset_path, "labels", "train", "1.txt")
        with open(labels_path, "r") as f:
            first_line = f.readline().strip()
        with open(labels_path, "a") as f:
            f.write(f"{first_line} {track_id}")

        dataset = Dataset.import_from(dataset_path, self.IMPORTER.NAME)
        self.compare_datasets(expected_dataset, dataset)


class YoloUltralyticsSegmentationImporterTest(YoloUltralyticsDetectionImporterTest):
    IMPORTER = YoloUltralyticsSegmentationImporter
    ASSETS = [
        "yolo_ultralytics_segmentation",
    ]

    @staticmethod
    def _asset_dataset():
        return Dataset.from_iterable(
            [
                DatasetItem(
                    id=1,
                    subset="train",
                    media=Image.from_numpy(data=np.ones((10, 15, 3))),
                    annotations=[
                        Polygon([1.5, 1.0, 6.0, 1.0, 6.0, 5.0], label=2),
                        Polygon([3.0, 1.5, 6.0, 1.5, 6.0, 7.5, 4.5, 7.5, 3.75, 3.0], label=4),
                    ],
                ),
            ],
            categories=["label_" + str(i) for i in range(10)],
        )


class YoloUltralyticsOrientedBoxesImporterTest(
    CompareDatasetsRotationMixin, YoloUltralyticsDetectionImporterTest
):
    IMPORTER = YoloUltralyticsOrientedBoxesImporter
    ASSETS = ["yolo_ultralytics_oriented_boxes"]

    @staticmethod
    def _asset_dataset():
        return Dataset.from_iterable(
            [
                DatasetItem(
                    id=1,
                    subset="train",
                    media=Image.from_numpy(data=np.ones((10, 15, 3))),
                    annotations=[
                        Bbox(1, 2, 3, 4, label=2, attributes=dict(rotation=30)),
                        Bbox(3, 2, 6, 2, label=4, attributes=dict(rotation=120)),
                    ],
                ),
            ],
            categories=["label_" + str(i) for i in range(10)],
        )


class YoloUltralyticsPoseImporterTest(YoloUltralyticsDetectionImporterTest):
    IMPORTER = YoloUltralyticsPoseImporter
    ASSETS = [
        "yolo_ultralytics_pose",
        "yolo_ultralytics_pose_two_values_per_point",
    ]

    def test_can_detect(self):
        for asset in self.ASSETS:
            dataset_dir = get_test_asset_path("yolo_dataset", asset)
            detected_formats = Environment().detect_dataset(dataset_dir)
            assert detected_formats == [self.IMPORTER.NAME]

    @staticmethod
    def _asset_dataset():
        return Dataset.from_iterable(
            [
                DatasetItem(
                    id="1",
                    subset="train",
                    media=Image.from_numpy(data=np.ones((5, 10, 3))),
                    annotations=[
                        Skeleton(
                            [
                                Points([1.5, 2.0], [2], label=1),
                                Points([4.5, 4.0], [2], label=2),
                                Points([7.5, 6.0], [2], label=3),
                            ],
                            label=0,
                        ),
                    ],
                ),
            ],
            categories={
                AnnotationType.label: LabelCategories.from_iterable(
                    [
                        "skeleton_label",
                        ("skeleton_label_point_0", "skeleton_label"),
                        ("skeleton_label_point_1", "skeleton_label"),
                        ("skeleton_label_point_2", "skeleton_label"),
                    ]
                ),
                AnnotationType.points: PointsCategories.from_iterable(
                    [
                        (
                            0,
                            [
                                "skeleton_label_point_0",
                                "skeleton_label_point_1",
                                "skeleton_label_point_2",
                            ],
                            set(),
                        )
                    ],
                ),
            },
        )


class YoloUltralyticsClassificationImporterTest(YoloImporterTest):
    IMPORTER = YoloUltralyticsClassificationImporter
    ASSETS = ["yolo_ultralytics_classification"]

    def test_can_find_sources_in_subfolder(self, test_dir):
        subfolder_path = osp.join(test_dir, "subfolder")
        shutil.copytree(get_test_asset_path("yolo_dataset", self.ASSETS[0]), subfolder_path)
        open(osp.join(subfolder_path, "random.file"), "w").close()
        sources = self.IMPORTER()(test_dir)
        assert len(sources) == 1
        assert subfolder_path in sources[0]["url"]

    def test_can_detect(self):
        dataset_dir = get_test_asset_path("yolo_dataset", "yolo_ultralytics_classification")
        detected_formats = Environment().detect_dataset(dataset_dir)
        assert self.IMPORTER.NAME in detected_formats

    def test_can_not_detect_dataset_if_subset_folder_contains_other_files(self, test_dir):
        dataset_path = osp.join(test_dir, "dataset")
        shutil.copytree(get_test_asset_path("yolo_dataset", self.ASSETS[0]), dataset_path)

        open(osp.join(dataset_path, "train", "random.file"), "a").close()

        detected_formats = Environment().detect_dataset(dataset_path)
        assert self.IMPORTER.NAME not in detected_formats

    @staticmethod
    def _asset_dataset():
        return Dataset.from_iterable(
            [
                DatasetItem(
                    id="label_0/1",
                    subset="train",
                    media=Image.from_numpy(data=np.ones((10, 15, 3))),
                    annotations=[Label(label=0)],
                ),
                DatasetItem(
                    id="label_0/2",
                    subset="train",
                    media=Image.from_numpy(data=np.ones((10, 15, 3))),
                    annotations=[Label(label=0)],
                ),
                DatasetItem(
                    id="label_1/3",
                    subset="train",
                    media=Image.from_numpy(data=np.ones((10, 15, 3))),
                    annotations=[Label(label=1)],
                ),
            ],
            categories=["label_0", "label_1"],
        )

    @mark_requirement(Requirements.DATUM_GENERAL_REQ)
    def test_can_import_with_exif_rotated_images(self, test_dir):
        expected_dataset = Dataset.from_iterable(
            [
                DatasetItem(
                    id="label_1/3",
                    subset="train",
                    media=Image.from_numpy(data=np.ones((15, 10, 3))),
                    annotations=[Label(label=0)],
                ),
            ],
            categories=["label_1"],
        )

        dataset_path = osp.join(test_dir, "dataset")
        shutil.copytree(
            get_test_asset_path("yolo_dataset", "yolo_ultralytics_classification"), dataset_path
        )
        shutil.rmtree(osp.join(dataset_path, "train", "label_0"))

        # Add exif rotation for image
        image_path = osp.join(dataset_path, "train", "label_1", "3.jpg")
        img = PILImage.open(image_path)
        exif = img.getexif()
        exif.update(
            [
                (ExifTags.Base.ResolutionUnit, 3),
                (ExifTags.Base.XResolution, 28.0),
                (ExifTags.Base.YCbCrPositioning, 1),
                (ExifTags.Base.Orientation, 6),
                (ExifTags.Base.YResolution, 28.0),
            ]
        )
        img.save(image_path, exif=exif)

        dataset = Dataset.import_from(dataset_path, self.IMPORTER.NAME)

        self.compare_datasets(expected_dataset, dataset, require_media=True)


class YoloExtractorTest:
    IMPORTER = YoloImporter
    EXTRACTOR = YoloBase

    def _prepare_dataset(self, path: str, anno=None) -> Dataset:
        if anno is None:
            anno = Bbox(1, 1, 2, 4, label=0)
        dataset = Dataset.from_iterable(
            [
                DatasetItem(
                    "a",
                    subset="train",
                    media=Image.from_numpy(np.ones((5, 10, 3))),
                    annotations=[anno],
                )
            ],
            categories=["test"],
        )
        dataset.export(path, self.EXTRACTOR.NAME, save_media=True)
        return dataset

    @staticmethod
    def _get_annotation_dir(subset="train"):
        return f"obj_{subset}_data"

    @staticmethod
    def _get_image_dir(subset="train"):
        return f"obj_{subset}_data"

    @staticmethod
    def _make_some_annotation_values():
        return [0.5, 0.5, 0.5, 0.5]

    @mark_requirement(Requirements.DATUM_GENERAL_REQ)
    def test_can_parse(self, helper_tc, test_dir):
        expected = self._prepare_dataset(test_dir)
        actual = Dataset.import_from(test_dir, self.IMPORTER.NAME)
        compare_datasets(helper_tc, expected, actual)

    def test_can_report_invalid_data_file(self, test_dir):
        with pytest.raises(DatasetImportError, match="Can't read dataset descriptor file"):
            self.EXTRACTOR(test_dir)

    @mark_requirement(Requirements.DATUM_ERROR_REPORTING)
    def test_can_report_invalid_ann_line_format(self, test_dir):
        self._prepare_dataset(test_dir)
        with open(osp.join(test_dir, self._get_annotation_dir(), "a.txt"), "w") as f:
            f.write("1 2 3\n")

        with pytest.raises(AnnotationImportError) as capture:
            Dataset.import_from(test_dir, self.IMPORTER.NAME).init_cache()
        assert isinstance(capture.value.__cause__, InvalidAnnotationError)
        assert "Unexpected field count" in str(capture.value.__cause__)

    @mark_requirement(Requirements.DATUM_ERROR_REPORTING)
    def test_can_report_invalid_label(self, test_dir):
        self._prepare_dataset(test_dir)
        with open(osp.join(test_dir, self._get_annotation_dir(), "a.txt"), "w") as f:
            f.write(" ".join(str(v) for v in [10] + self._make_some_annotation_values()))

        with pytest.raises(AnnotationImportError) as capture:
            Dataset.import_from(test_dir, self.IMPORTER.NAME).init_cache()
        assert isinstance(capture.value.__cause__, UndeclaredLabelError)
        assert capture.value.__cause__.id == "10"

    @mark_requirement(Requirements.DATUM_ERROR_REPORTING)
    @pytest.mark.parametrize(
        "field, field_name",
        [
            (1, "bbox center x"),
            (2, "bbox center y"),
            (3, "bbox width"),
            (4, "bbox height"),
        ],
    )
    def test_can_report_invalid_field_type(self, field, field_name, test_dir):
        self._check_can_report_invalid_field_type(field, field_name, test_dir)

    def _check_can_report_invalid_field_type(self, field, field_name, test_dir):
        self._prepare_dataset(test_dir)
        with open(osp.join(test_dir, self._get_annotation_dir(), "a.txt"), "w") as f:
            values = [0] + self._make_some_annotation_values()
            assert field <= len(values)
            if field == len(values):
                values.append(None)
            values[field] = "a"
            f.write(" ".join(str(v) for v in values))

        with pytest.raises(AnnotationImportError) as capture:
            Dataset.import_from(test_dir, self.IMPORTER.NAME).init_cache()
        assert isinstance(capture.value.__cause__, InvalidAnnotationError)
        assert field_name in str(capture.value.__cause__)

    @mark_requirement(Requirements.DATUM_ERROR_REPORTING)
    def test_can_report_missing_ann_file(self, test_dir):
        self._prepare_dataset(test_dir)
        os.remove(osp.join(test_dir, self._get_annotation_dir(), "a.txt"))

        with pytest.raises(FileNotFoundError):
            Dataset.import_from(test_dir, self.IMPORTER.NAME).init_cache()

    @mark_requirement(Requirements.DATUM_ERROR_REPORTING)
    def test_can_report_missing_image_info(self, test_dir):
        self._prepare_dataset(test_dir)
        os.remove(osp.join(test_dir, self._get_image_dir(), "a.jpg"))

        with pytest.raises(DatasetImportError, match="Can't find image info"):
            Dataset.import_from(test_dir, self.IMPORTER.NAME).init_cache()

    @mark_requirement(Requirements.DATUM_ERROR_REPORTING)
    def test_can_report_undecodable_image(self, test_dir):
        self._prepare_dataset(test_dir)
        with open(osp.join(test_dir, self._get_image_dir(), "a.jpg"), "wb") as f:
            f.write(b"not an image")

        with pytest.raises(DatasetImportError, match="Can't find image info"):
            Dataset.import_from(test_dir, self.IMPORTER.NAME).init_cache()

    @mark_requirement(Requirements.DATUM_ERROR_REPORTING)
    def test_can_report_missing_subset_info(self, test_dir):
        self._prepare_dataset(test_dir)
        os.remove(osp.join(test_dir, "train.txt"))

        with pytest.raises(DatasetImportError) as capture:
            Dataset.import_from(test_dir, self.IMPORTER.NAME).init_cache()
        assert isinstance(capture.value.__cause__, InvalidAnnotationError)
        assert "subset list file" in str(capture.value.__cause__)


class YoloUltralyticsDetectionExtractorTest(YoloExtractorTest):
    IMPORTER = YoloUltralyticsDetectionImporter
    EXTRACTOR = YoloUltralyticsDetectionBase

    @staticmethod
    def _get_annotation_dir(subset="train"):
        return osp.join("labels", subset)

    @staticmethod
    def _get_image_dir(subset="train"):
        return osp.join("images", subset)

    @mark_requirement(Requirements.DATUM_ERROR_REPORTING)
    def test_can_report_missing_subset_folder(self, test_dir):
        dataset_path = osp.join(test_dir, "dataset")
        shutil.copytree(get_test_asset_path("yolo_dataset", self.IMPORTER.NAME), dataset_path)
        shutil.rmtree(osp.join(dataset_path, "images", "train"))

        with pytest.raises(DatasetImportError) as capture:
            Dataset.import_from(dataset_path, self.IMPORTER.NAME).init_cache()
        assert isinstance(capture.value.__cause__, InvalidAnnotationError)
        assert "subset image folder" in str(capture.value.__cause__)

    def test_can_report_missing_ann_file(self, test_dir):
        # YoloUltralytics does not require annotation files
        # This empty test is needed to not run the test with the same name from the parent class
        pass

    @mark_requirement(Requirements.DATUM_ERROR_REPORTING)
    def test_can_import_with_missing_ann_file(self, test_dir, helper_tc):
        source_dataset = self._prepare_dataset(test_dir)
        os.remove(osp.join(test_dir, self._get_annotation_dir(), "a.txt"))
        actual = Dataset.import_from(test_dir, self.IMPORTER.NAME)
        source_dataset.get("a", subset="train").annotations.clear()
        compare_datasets(helper_tc, source_dataset, actual)

    @mark_requirement(Requirements.DATUM_ERROR_REPORTING)
    @pytest.mark.parametrize(
        "field, field_name",
        [
            (1, "bbox center x"),
            (2, "bbox center y"),
            (3, "bbox width"),
            (4, "bbox height"),
            (5, "bbox track id"),
        ],
    )
    def test_can_report_invalid_field_type(self, field, field_name, test_dir):
        self._check_can_report_invalid_field_type(field, field_name, test_dir)


class YoloUltralyticsSegmentationExtractorTest(YoloUltralyticsDetectionExtractorTest):
    IMPORTER = YoloUltralyticsSegmentationImporter
    EXTRACTOR = YoloUltralyticsSegmentationBase

    def _prepare_dataset(self, path: str, anno=None) -> Dataset:
        return super()._prepare_dataset(
            path, anno=Polygon(points=[1, 1, 2, 4, 4, 2, 8, 8], label=0)
        )

    @staticmethod
    def _make_some_annotation_values():
        return [0.5, 0.5] * 3

    @mark_requirement(Requirements.DATUM_ERROR_REPORTING)
    @pytest.mark.parametrize(
        "field, field_name",
        [
            (1, "polygon point 0 x"),
            (2, "polygon point 0 y"),
            (3, "polygon point 1 x"),
            (4, "polygon point 1 y"),
            (5, "polygon point 2 x"),
            (6, "polygon point 2 y"),
            (7, "polygon track id"),
        ],
    )
    def test_can_report_invalid_field_type(self, field, field_name, test_dir):
        self._check_can_report_invalid_field_type(field, field_name, test_dir)


class YoloUltralyticsOrientedBoxesExtractorTest(YoloUltralyticsDetectionExtractorTest):
    IMPORTER = YoloUltralyticsOrientedBoxesImporter
    EXTRACTOR = YoloUltralyticsOrientedBoxesBase

    def _prepare_dataset(self, path: str, anno=None) -> Dataset:
        return super()._prepare_dataset(
            path, anno=Bbox(1, 1, 2, 4, label=0, attributes=dict(rotation=30))
        )

    @staticmethod
    def _make_some_annotation_values():
        return [0.5, 0.5] * 4

    @mark_requirement(Requirements.DATUM_GENERAL_REQ)
    def test_can_parse(self, helper_tc, test_dir):
        expected = self._prepare_dataset(test_dir)
        actual = Dataset.import_from(test_dir, self.IMPORTER.NAME)
        assert abs(list(actual)[0].annotations[0].attributes["rotation"] - 30) < 0.001
        compare_datasets(helper_tc, expected, actual, ignored_attrs=["rotation"])

    @mark_requirement(Requirements.DATUM_ERROR_REPORTING)
    @pytest.mark.parametrize(
        "field, field_name",
        [
            (1, "bbox point 0 x"),
            (2, "bbox point 0 y"),
            (3, "bbox point 1 x"),
            (4, "bbox point 1 y"),
            (5, "bbox point 2 x"),
            (6, "bbox point 2 y"),
            (9, "bbox track id"),
        ],
    )
    def test_can_report_invalid_field_type(self, field, field_name, test_dir):
        self._check_can_report_invalid_field_type(field, field_name, test_dir)


class YoloUltralyticsPoseExtractorTest(YoloUltralyticsDetectionExtractorTest):
    IMPORTER = YoloUltralyticsPoseImporter
    EXTRACTOR = YoloUltralyticsPoseBase

    def _prepare_dataset(self, path: str, anno=None) -> Dataset:
        dataset = Dataset.from_iterable(
            [
                DatasetItem(
                    "a",
                    subset="train",
                    media=Image.from_numpy(np.ones((5, 10, 3))),
                    annotations=[
                        Skeleton(
                            [
                                Points([1, 2], [Points.Visibility.visible.value], label=1),
                                Points([3, 6], [Points.Visibility.visible.value], label=2),
                                Points([4, 5], [Points.Visibility.visible.value], label=3),
                                Points([8, 7], [Points.Visibility.visible.value], label=4),
                            ],
                            label=0,
                        )
                    ],
                )
            ],
            categories={
                AnnotationType.label: LabelCategories.from_iterable(
                    [
                        "test",
                        ("test_point_0", "test"),
                        ("test_point_1", "test"),
                        ("test_point_2", "test"),
                        ("test_point_3", "test"),
                    ]
                ),
                AnnotationType.points: PointsCategories.from_iterable(
                    [(0, ["test_point_0", "test_point_1", "test_point_2", "test_point_3"], set())]
                ),
            },
        )
        dataset.export(path, self.EXTRACTOR.NAME, save_media=True)
        return dataset

    def _prepare_dataset_different_skeletons(self, path: str, anno=None) -> Dataset:
        dataset = Dataset.from_iterable(
            [
                DatasetItem(
                    "a",
                    subset="train",
                    media=Image.from_numpy(np.ones((5, 10, 3))),
                    annotations=[
                        Skeleton(
                            [
                                Points([1, 2], [Points.Visibility.visible.value], label=2),
                                Points([3, 6], [Points.Visibility.visible.value], label=3),
                                Points([4, 5], [Points.Visibility.visible.value], label=4),
                                Points([8, 7], [Points.Visibility.visible.value], label=5),
                            ],
                            label=0,
                        ),
                        Skeleton(
                            [
                                Points([1, 2], [Points.Visibility.visible.value], label=6),
                                Points([3, 6], [Points.Visibility.visible.value], label=7),
                            ],
                            label=1,
                        ),
                    ],
                )
            ],
            categories={
                AnnotationType.label: LabelCategories.from_iterable(
                    [
                        "test",
                        "test2",
                        ("test_point_0", "test"),
                        ("test_point_1", "test"),
                        ("test_point_2", "test"),
                        ("test_point_3", "test"),
                        ("test2_point_0", "test2"),
                        ("test2_point_1", "test2"),
                    ]
                ),
                AnnotationType.points: PointsCategories.from_iterable(
                    [
                        (
                            0,
                            ["test_point_0", "test_point_1", "test_point_2", "test_point_3"],
                            set(),
                        ),
                        (1, ["test2_point_0", "test2_point_1"], set()),
                    ]
                ),
            },
        )
        dataset.export(path, self.EXTRACTOR.NAME, save_media=True)
        return dataset

    @staticmethod
    def _make_some_annotation_values():
        return [0.5, 0.5, 0.5, 0.5] + [0.5, 0.5, 2] * 4

    @mark_requirement(Requirements.DATUM_ERROR_REPORTING)
    @pytest.mark.parametrize(
        "field, field_name",
        [
            (5, "skeleton point 0 x"),
            (6, "skeleton point 0 y"),
            (7, "skeleton point 0 visibility"),
            (8, "skeleton point 1 x"),
            (9, "skeleton point 1 y"),
            (10, "skeleton point 1 visibility"),
            (17, "skeleton track id"),
        ],
    )
    def test_can_report_invalid_field_type(self, field, field_name, test_dir):
        self._check_can_report_invalid_field_type(field, field_name, test_dir)

    def test_can_use_sub_labels_hint(self, test_dir, helper_tc):
        source_dataset = self._prepare_dataset_different_skeletons(test_dir)
        expected_dataset = Dataset.from_iterable(
            source_dataset,
            categories={
                AnnotationType.label: LabelCategories.from_iterable(
                    [
                        "test",
                        "test2",
                        ("custom_name", "test"),
                        ("another_custom_name", "test"),
                        ("test_name", "test"),
                        ("42", "test"),
                        ("custom_name_2", "test2"),
                        ("another_custom_name_2", "test2"),
                    ],
                ),
                AnnotationType.points: PointsCategories.from_iterable(
                    [
                        (0, ["custom_name", "another_custom_name", "test_name", "42"], set()),
                        (1, ["custom_name_2", "another_custom_name_2"], set()),
                    ]
                ),
            },
        )
        parsed_dataset = Dataset.import_from(
            test_dir,
            self.IMPORTER.NAME,
            skeleton_sub_labels={
                "test": ["custom_name", "another_custom_name", "test_name", "42"],
                "test2": ["custom_name_2", "another_custom_name_2"],
            },
        )
        compare_datasets(helper_tc, expected_dataset, parsed_dataset)

    def test_can_report_too_many_sub_labels_in_hint(self, test_dir):
        self._prepare_dataset_different_skeletons(test_dir)
        with pytest.raises(DatasetImportError) as capture:
            Dataset.import_from(
                test_dir,
                self.IMPORTER.NAME,
                skeleton_sub_labels={
                    "test": [
                        "custom_name",
                        "another_custom_name",
                        "test_name",
                        "42",
                        "extra_sub_label",
                    ],
                    "test2": ["sub_label_1", "sub_label_2"],
                },
            )
        assert isinstance(capture.value.__cause__, InvalidAnnotationError)
        assert "Number of points in skeletons according to config file" in str(
            capture.value.__cause__
        )

    def test_can_report_the_lack_of_skeleton_label_in_hint(self, test_dir):
        self._prepare_dataset_different_skeletons(test_dir)
        with pytest.raises(DatasetImportError) as capture:
            Dataset.import_from(
                test_dir,
                self.IMPORTER.NAME,
                skeleton_sub_labels={
                    "test2": ["sub_label_1", "sub_label_2"],
                },
            )
        assert isinstance(capture.value.__cause__, InvalidAnnotationError)
        assert "Labels from config file are absent" in str(capture.value.__cause__)

    def test_can_import_if_sub_label_hint_has_extra_skeletons(self, test_dir, helper_tc):
        source_dataset = self._prepare_dataset_different_skeletons(test_dir)
        parsed_dataset = Dataset.import_from(
            test_dir,
            self.IMPORTER.NAME,
            skeleton_sub_labels={
                "test": ["test_point_0", "test_point_1", "test_point_2", "test_point_3"],
                "test2": ["test2_point_0", "test2_point_1"],
                "no_such_name": ["only_one"],
            },
        )
        compare_datasets(helper_tc, source_dataset, parsed_dataset)


class YoloUltralyticsClassificationExtractorTest:
    @mark_requirement(Requirements.DATUM_GENERAL_REQ)
    def test_can_parse(self, helper_tc, test_dir):
        expected = Dataset.from_iterable(
            [
                DatasetItem(
                    "test_label/a",
                    subset="train",
                    media=Image.from_numpy(np.ones((5, 10, 3))),
                    annotations=[Label(0)],
                )
            ],
            categories=["test_label"],
        )
        expected.export(test_dir, YoloUltralyticsClassificationBase.NAME, save_media=True)
        actual = Dataset.import_from(test_dir, YoloUltralyticsClassificationImporter.NAME)
        compare_datasets(helper_tc, expected, actual)
