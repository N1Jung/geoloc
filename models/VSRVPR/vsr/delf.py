import os
from typing import Any, Dict, List, Optional

import numpy as np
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
        max_feature_num: int = 200,
        score_threshold: float = 100.0,
        image_scales: Optional[List] = None,
    ):
        self.model_dir = model_dir
        self.call_endpoint = call_endpoint
        self.use_tensorrt = use_tensorrt
        self._model = None
        self._trt_model = None
        tf.config.optimizer.set_jit(use_jit)
        if use_jit:
            LOGGER.info("XLA JIT compilation enabled for faster inference.")
        self.max_feature_num = tf.convert_to_tensor(max_feature_num, dtype=tf.int32)
        self.score_threshold = tf.convert_to_tensor(score_threshold, dtype=tf.float32)
        self.image_scales = image_scales
        if self.image_scales is None:
            self.image_scales = tf.convert_to_tensor(
                [0.25, 0.3536, 0.5, 0.7071, 1.0, 1.4142, 2.0], dtype=tf.float32
            )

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

    def __call__(self, image) -> Dict[str, Any]:
        inputs = tf.image.convert_image_dtype(image["image"], tf.float32)
        result = self.model(
            inputs,
            max_feature_num=self.max_feature_num,
            score_threshold=self.score_threshold,
            image_scales=self.image_scales,
        )
        return {
            k: np.asarray(v)
            for k, v in result.items()
            if k in ["descriptors", "locations"]
        }
