import unittest

from app.integrations.camera import parse_source


class ParseSourceTests(unittest.TestCase):
    def test_rtsp_and_http_are_streams(self):
        self.assertEqual(parse_source("rtsp://u:p@10.0.0.5:554/stream2"), ("stream", "rtsp://u:p@10.0.0.5:554/stream2"))
        self.assertEqual(parse_source("http://192.168.1.15:8080/video"), ("stream", "http://192.168.1.15:8080/video"))

    def test_video_file_is_a_stream(self):
        self.assertEqual(parse_source("temp_videos/demo.mp4"), ("stream", "temp_videos/demo.mp4"))

    def test_index_is_a_local_camera(self):
        self.assertEqual(parse_source("0"), ("local", 0))
        self.assertEqual(parse_source(" 1 "), ("local", 1))

    def test_linux_device_is_a_local_camera(self):
        self.assertEqual(parse_source("/dev/video2"), ("local", "/dev/video2"))

    def test_empty(self):
        self.assertEqual(parse_source(""), ("stream", ""))
        self.assertEqual(parse_source(None), ("stream", ""))


if __name__ == "__main__":
    unittest.main()
