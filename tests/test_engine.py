"""正式引擎回归测试；所有样本由测试生成，不依赖客户数据。"""

from pathlib import Path
import sys
import tempfile
from threading import Event
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
from google.protobuf.message import DecodeError

import crop_engine as engine
import label_pb2


class CropEngineTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="图像裁剪测试_")
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.bg = self.root / "中文背景"
        self.source = self.bg / "source"
        self.labels = self.bg / "label"
        self.source.mkdir(parents=True)
        self.labels.mkdir()
        self.image = self.source / "样本.PNG"
        engine.cv_imwrite(self.image, np.full((100, 80, 3), 100, dtype=np.uint8))
        self.contour = np.array([[[20, 25]], [[45, 25]], [[45, 74]], [[20, 74]]], dtype=np.int32)
        engine.to_segment_label(self.labels / "样本.aqlabel", [[self.contour]], 80, 100)
        self.logs = []

    def make_engine(self, **kwargs):
        params = dict(bg_path=self.bg, obj_path="", output_path=self.root / "中文输出",
                      crop_height=60, overlap=20, paste_density=0, callback=self.logs.append)
        params.update(kwargs)
        return engine.CropEngine(**params)

    @staticmethod
    def read_label(path):
        label = label_pb2.Label()
        label.ParseFromString(path.read_bytes())
        return label

    def assert_outputs(self, output, count, height, dataset_type, regions=1):
        images = sorted((output / "source").glob("*.png"))
        labels = sorted((output / "label").glob("*.aqlabel"))
        self.assertEqual(len(images), count)
        self.assertEqual(len(labels), count)
        self.assertEqual({p.stem for p in images}, {str(i) for i in range(1, count + 1)})
        self.assertEqual({p.stem for p in images}, {p.stem for p in labels})
        for image, label_path in zip(images, labels):
            with self.subTest(file=image.name):
                self.assertEqual(engine.cv_imread(image).shape, (height, 80, 3))
                label = self.read_label(label_path)
                self.assertEqual((label.img_size.width, label.img_size.height), (80, height))
                self.assertEqual(label.dataset_type, dataset_type)
                self.assertEqual(len(label.regions), regions)
                for region in label.regions:
                    points = region.polygon.outer.points
                    self.assertGreaterEqual(len(points), 3)
                    if dataset_type == label_pb2.Label.Detection:
                        self.assertEqual(len(points), 4)
                    self.assertTrue(all(0 <= p.x <= 80 and 0 <= p.y <= height for p in points))

    def test_crop_full_and_segment_detection_with_chinese_paths(self):
        for mode in ("crop", "full"):
            for label_format, kind in (("segment", label_pb2.Label.Segment),
                                       ("detection", label_pb2.Label.Detection)):
                with self.subTest(mode=mode, label_format=label_format):
                    output = self.root / f"结果_{mode}_{label_format}"
                    cropper = self.make_engine(output_path=output, output_mode=mode,
                                               label_format=label_format, repeat_time=2)
                    self.assertIs(cropper.crop(), True)
                    self.assert_outputs(output, 4 if mode == "crop" else 2,
                                        60 if mode == "crop" else 100, kind)

    def test_empty_object_path_does_not_scan_current_directory(self):
        for value in (None, "", "   "):
            with self.subTest(value=value):
                cropper = self.make_engine(obj_path=value)
                self.assertIsNone(cropper.obj_path)
                with patch.object(engine.os, "walk") as walk:
                    cropper.load_obj_images()
                    walk.assert_not_called()
                self.assertEqual(cropper.obj_images, [])

    def test_empty_object_directory_still_outputs_background(self):
        objects = self.root / "空杂质"
        objects.mkdir()
        cropper = self.make_engine(obj_path=objects)
        self.assertIs(cropper.crop(), True)
        self.assertEqual(cropper.obj_images, [])
        self.assert_outputs(cropper.output_path, 2, 60, label_pb2.Label.Segment)

    def test_unlabelled_background_is_valid(self):
        (self.labels / "样本.aqlabel").unlink()
        cropper = self.make_engine()
        self.assertIs(cropper.crop(), True)
        self.assert_outputs(cropper.output_path, 2, 60, label_pb2.Label.Segment, regions=0)

    def test_parameter_validation(self):
        invalid = [
            {"crop_height": 0}, {"crop_height": -1}, {"crop_height": 60.5},
            {"crop_height": True}, {"overlap": 60}, {"overlap": 61},
            {"overlap": -1}, {"overlap": 2.5}, {"overlap": False},
            {"repeat_time": 0}, {"repeat_time": -1}, {"repeat_time": 1.5},
            {"repeat_time": True},
            {"edge_rate": -0.1}, {"edge_rate": 1.1}, {"edge_rate": float("nan")},
            {"edge_rate": float("inf")}, {"edge_rate": "0.2"},
            {"paste_density": -1}, {"paste_density": 10.1},
            {"paste_density": float("nan")}, {"paste_density": float("inf")},
            {"output_mode": "invalid"}, {"label_format": "invalid"},
            {"bg_path": ""}, {"output_path": ""},
        ]
        for params in invalid:
            with self.subTest(params=params):
                with self.assertRaises(ValueError):
                    self.make_engine(**params)
        self.assertFalse((self.root / "中文输出").exists())

    def test_parameter_boundaries_and_revalidation(self):
        for edge_rate in (0, 1):
            for density in (0, 10):
                self.make_engine(overlap=0, repeat_time=1, edge_rate=edge_rate,
                                 paste_density=density)
        cropper = self.make_engine()
        cropper.overlap = cropper.crop_height
        with self.assertRaisesRegex(ValueError, "overlap"):
            cropper.crop()
        self.assertFalse(cropper.output_path.exists())

    def test_nonempty_output_is_preserved(self):
        for directory_name in ("source", "label"):
            with self.subTest(directory=directory_name):
                output = self.root / f"保护_{directory_name}"
                directory = output / directory_name
                directory.mkdir(parents=True)
                existing = directory / "1.png"
                existing.write_bytes(b"original user data")
                cropper = self.make_engine(output_path=output)
                with self.assertRaisesRegex(FileExistsError, "输出目录必须为空"):
                    cropper.crop()
                self.assertEqual(existing.read_bytes(), b"original user data")
                self.assertEqual(list(directory.iterdir()), [existing])
                self.assertFalse(any("[OK]" in line for line in self.logs))

    def test_nonempty_nested_output_directory_is_protected(self):
        output = self.root / "非空目录"
        (output / "source" / "旧数据").mkdir(parents=True)
        with self.assertRaises(FileExistsError):
            self.make_engine(output_path=output).crop()
        self.assertTrue((output / "source" / "旧数据").is_dir())

    def test_empty_output_directories_are_accepted(self):
        cropper = self.make_engine()
        (cropper.output_path / "source").mkdir(parents=True)
        (cropper.output_path / "label").mkdir()
        (cropper.output_path / "保留说明.txt").write_text("用户文件", encoding="utf-8")
        self.assertIs(cropper.crop(), True)
        self.assertTrue((cropper.output_path / "保留说明.txt").is_file())

    def test_writers_never_overwrite(self):
        existing = self.root / "已有文件"
        existing.write_bytes(b"original")
        with self.assertRaises(FileExistsError):
            engine.cv_imwrite(existing, np.zeros((5, 5, 3), dtype=np.uint8))
        with self.assertRaises(FileExistsError):
            engine.save_label(existing, label_pb2.Label())
        self.assertEqual(existing.read_bytes(), b"original")

    def test_cancel_before_processing_returns_false_without_outputs(self):
        event = Event()
        event.set()
        cropper = self.make_engine(cancel_event=event)
        self.assertIs(cropper.crop(), False)
        self.assertFalse(cropper.output_path.exists())
        self.assertFalse(any("[OK]" in line for line in self.logs))

    def test_cancel_after_first_crop_preserves_complete_pair(self):
        event = Event()

        def callback(message):
            self.logs.append(message)
            if "已生成:" in message:
                event.set()

        cropper = self.make_engine(cancel_event=event, callback=callback, repeat_time=2)
        self.assertIs(cropper.crop(), False)
        self.assert_outputs(cropper.output_path, 1, 60, label_pb2.Label.Segment)
        self.assertFalse(any("[OK]" in line for line in self.logs))

    def test_cancel_between_full_repeats_and_backgrounds(self):
        for repeat_time in (1, 2):
            with self.subTest(repeat_time=repeat_time):
                event = Event()
                second = self.source / "第二张.png"
                if not second.exists():
                    engine.cv_imwrite(second, np.zeros((100, 80, 3), dtype=np.uint8))

                def callback(message):
                    if "已生成:" in message:
                        event.set()

                cropper = self.make_engine(output_path=self.root / f"取消_{repeat_time}",
                                           cancel_event=event, callback=callback,
                                           output_mode="full", repeat_time=repeat_time)
                self.assertIs(cropper.crop(), False)
                self.assertEqual(len(list((cropper.output_path / "source").iterdir())), 1)
                self.assertEqual(len(list((cropper.output_path / "label").iterdir())), 1)

    def test_cancel_after_background_build_before_output(self):
        original = engine.build_pasted_background
        for mode in ("crop", "full"):
            with self.subTest(mode=mode):
                event = Event()

                def build(*args, **kwargs):
                    result = original(*args, **kwargs)
                    event.set()
                    return result

                cropper = self.make_engine(output_path=self.root / f"构建后取消_{mode}",
                                           output_mode=mode, cancel_event=event)
                with patch.object(engine, "build_pasted_background", side_effect=build):
                    self.assertIs(cropper.crop(), False)
                self.assertEqual(list((cropper.output_path / "source").iterdir()), [])
                self.assertEqual(list((cropper.output_path / "label").iterdir()), [])

    def test_labels_match_only_aqlabel_case_insensitively(self):
        label = self.labels / "样本.aqlabel"
        label.unlink()
        (self.labels / "样本.txt").write_text("not a label", encoding="utf-8")
        self.assertIsNone(engine.find_label_file_for_image(self.image))
        upper = self.labels / "样本.AQLABEL"
        engine.to_segment_label(upper, [[self.contour]], 80, 100)
        self.assertEqual(engine.find_label_file_for_image(self.image), upper)
        self.assertEqual(len(engine.from_label_points(upper)), 1)
        direct = self.root / "Case.JPG"
        engine.cv_imwrite(direct, np.zeros((8, 8, 3), dtype=np.uint8))
        self.assertIsNone(engine.find_label_file_for_image(direct))
        direct_label = self.root / "case.aqlabel"
        engine.to_segment_label(direct_label, [], 8, 8)
        self.assertEqual(engine.find_label_file_for_image(direct), direct_label)

    def test_corrupt_background_raises_in_both_modes(self):
        self.image.write_bytes(b"not an image")
        for mode in ("crop", "full"):
            with self.subTest(mode=mode):
                self.logs.clear()
                cropper = self.make_engine(output_path=self.root / f"坏图_{mode}", output_mode=mode)
                with self.assertRaisesRegex(ValueError, "无法读取背景图像"):
                    cropper.crop()
                self.assertFalse(any("[OK]" in line for line in self.logs))

    def test_corrupt_label_and_write_failure_are_not_swallowed(self):
        label_path = self.labels / "样本.aqlabel"
        label_path.write_bytes(b"\xff\xff")
        with self.assertRaises(DecodeError):
            self.make_engine().crop()
        self.assertFalse(any("[OK]" in line for line in self.logs))
        label_path.unlink()
        self.logs.clear()
        with patch.object(engine, "cv_imwrite", side_effect=OSError("模拟写入失败")):
            with self.assertRaisesRegex(OSError, "模拟写入失败"):
                self.make_engine().crop()
        self.assertFalse(any("[OK]" in line for line in self.logs))

    def test_corrupt_object_raises(self):
        (self.labels / "样本.aqlabel").unlink()
        objects = self.root / "坏杂质"
        objects.mkdir()
        (objects / "坏图.png").write_bytes(b"broken object")
        with self.assertRaisesRegex(ValueError, "无法读取杂质图像"):
            self.make_engine(obj_path=objects, paste_density=1).crop()
        self.assertFalse(any("[OK]" in line for line in self.logs))

    def test_missing_background_raises(self):
        with self.assertRaisesRegex(ValueError, "未找到背景图像"):
            self.make_engine(bg_path=self.root / "不存在").crop()

    def test_alpha_paste_pixels_and_label_contours(self):
        (self.labels / "样本.aqlabel").unlink()
        objects = self.root / "透明杂质"
        objects.mkdir()
        obj = np.zeros((24, 24, 4), dtype=np.uint8)
        obj[:, :, :3] = (200, 40, 60)
        obj[2:22, 2:22, 3] = 128
        obj[6:18, 6:18, 3] = 255
        engine.cv_imwrite(objects / "杂质.png", obj)
        for mode in ("crop", "full"):
            for label_format, kind in (("segment", label_pb2.Label.Segment),
                                       ("detection", label_pb2.Label.Detection)):
                with self.subTest(mode=mode, label_format=label_format):
                    cropper = self.make_engine(output_path=self.root / f"透明_{mode}_{label_format}",
                                               obj_path=objects, output_mode=mode,
                                               label_format=label_format, paste_density=1)
                    with patch.object(engine.random, "random", return_value=0.5), \
                            patch.object(engine.random, "randint", side_effect=[10, 10]):
                        self.assertIs(cropper.crop(), True)
                    output = engine.cv_imread(cropper.output_path / "source" / "1.png")
                    np.testing.assert_array_equal(output[10, 10], [100, 100, 100])
                    np.testing.assert_array_equal(output[12, 12], [150, 69, 79])
                    np.testing.assert_array_equal(output[16, 16], [200, 40, 60])
                    self.assertEqual(len(list((cropper.output_path / "source").glob("*.png"))),
                                     2 if mode == "crop" else 1)
                    label = self.read_label(cropper.output_path / "label" / "1.aqlabel")
                    self.assertEqual((label.img_size.width, label.img_size.height),
                                     (80, 60 if mode == "crop" else 100))
                    self.assertEqual(len(label.regions), 1)
                    self.assertEqual(label.dataset_type, kind)
                    if mode == "crop":
                        second = self.read_label(cropper.output_path / "label" / "2.aqlabel")
                        self.assertEqual(len(second.regions), 0)

    def test_merge_polygons_empty_overlap_threshold_and_transitive(self):
        self.assertEqual(engine.merge_polygons([]), [])
        self.assertEqual(engine.merge_polygons([[0, 0, 10, 10], [5, 5, 10, 10]], 0),
                         [[0, 0, 15, 15]])
        self.assertEqual(engine.merge_polygons([[0, 0, 10, 10], [13, 0, 5, 5]], 3),
                         [[0, 0, 18, 10]])
        separated = [[0, 0, 10, 10], [14, 0, 5, 5]]
        self.assertEqual(engine.merge_polygons(separated, 3), separated)
        self.assertEqual(engine.merge_polygons([[0, 0, 2, 2], [8, 0, 2, 2], [4, 0, 2, 2]], 2),
                         [[0, 0, 10, 2]])


if __name__ == "__main__":
    unittest.main()
