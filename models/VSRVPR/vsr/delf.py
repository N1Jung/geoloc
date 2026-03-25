import os
from typing import Any, Dict
from utils.logging import LOGGER

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"

import tensorflow as tf


class DELFWrapper:
    def __init__(
        self,
        model_dir: str,
        call_endpoint: str = "default",
        use_tensorrt: bool = False,
        use_jit: bool = False,
    ):
        self.model_dir = model_dir
        self.call_endpoint = call_endpoint
        self.use_tensorrt = use_tensorrt
        self._model = None
        self._trt_model = None
        tf.config.optimizer.set_jit(use_jit)
        if use_jit:
            LOGGER.info("XLA JIT compilation enabled for faster inference.")

    @property
    def model(self):
        if self._model is None:
            LOGGER.info(f"Loading DELF model from {self.model_dir}")
            self._model = tf.keras.layers.TFSMLayer(
                self.model_dir, call_endpoint=self.call_endpoint
            )
            LOGGER.info("DELF model loaded successfully.")

            if self.use_tensorrt:
                try:
                    from tensorflow.python.compiler.tensorrt import trt_convert as trt

                    LOGGER.info(
                        "Converting DELF model to TensorRT for GPU acceleration..."
                    )
                    converter = trt.TrtGraphConverterV2(
                        input_saved_model_dir=self.model_dir
                    )
                    converter.convert()
                    self._trt_model = converter.build(
                        input_fn=lambda: [tf.zeros([1, 800, 600, 3], dtype=tf.float32)]
                    )
                    LOGGER.info("TensorRT conversion complete.")
                except Exception as e:
                    LOGGER.warning(
                        f"TensorRT conversion failed: {e}. Continuing with standard model."
                    )
        return self._trt_model if self._trt_model else self._model

    def __call__(
        self,
        image,
        max_feature_num: int = 1000,
        score_threshold: float = 100.0,
        image_scales=None,
    ) -> Dict[str, Any]:
        if image_scales is None:
            image_scales = [0.25, 0.3536, 0.5, 0.7071, 1.0, 1.4142, 2.0]

        inputs = tf.image.convert_image_dtype(image["image"], tf.float32)
        scales = tf.convert_to_tensor(image_scales, dtype=tf.float32)
        max_features = tf.convert_to_tensor(max_feature_num, dtype=tf.int32)
        score_thresh = tf.convert_to_tensor(score_threshold, dtype=tf.float32)

        return self.model(
            inputs,
            max_feature_num=max_features,
            score_threshold=score_thresh,
            image_scales=scales,
        )
