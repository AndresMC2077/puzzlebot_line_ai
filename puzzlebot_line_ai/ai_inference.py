#!/usr/bin/env python3

import os
os.environ["YOLO_VERBOSE"] = "False"

import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image, CompressedImage
from std_msgs.msg import Float32MultiArray

import cv2
import numpy as np
import torch
from ultralytics import YOLO
from cv_bridge import CvBridge


class SignDetectorFinalNode(Node):
    def __init__(self):
        super().__init__('sign_detector_final_node')

        self.declare_parameter("model_path", os.path.expanduser("~/best_100epoch.pt"))
        self.declare_parameter("imgsz", 640)
        self.declare_parameter("conf_threshold", 0.35)
        self.declare_parameter("publish_debug_image", True)

        self.model_path = self.get_parameter("model_path").value
        self.imgsz = int(self.get_parameter("imgsz").value)
        self.conf_threshold = float(self.get_parameter("conf_threshold").value)
        self.publish_debug_image = bool(self.get_parameter("publish_debug_image").value)

        self.get_logger().info(f"Buscando archivo de pesos en: {self.model_path}")

        if not os.path.exists(self.model_path):
            self.get_logger().error(f"¡CRÍTICO! No se encontró el modelo en: {self.model_path}")
            raise FileNotFoundError(self.model_path)

        self.device = 0 if torch.cuda.is_available() else "cpu"
        self.get_logger().info(f"Usando dispositivo: {self.device}")

        self.model = YOLO(self.model_path)
        self.get_logger().info("Red neuronal cargada exitosamente.")

        self.bridge = CvBridge()

        self.subscription = self.create_subscription(
            CompressedImage,
            '/video_source/compressed',
            self.callback,
            10
        )

        self.image_publisher = self.create_publisher(
            Image,
            '/sign_detect',
            10
        )

        self.telemetry_publisher = self.create_publisher(
            Float32MultiArray,
            '/sign_telemetry',
            10
        )

    def callback(self, msg: CompressedImage):
        np_arr = np.frombuffer(msg.data, np.uint8)
        image = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)

        if image is None:
            self.get_logger().warn("Frame recibido vacío o corrupto.")
            return

        annotated_image = image.copy()
        telemetry_list = []

        try:
            results = self.model(
                image,
                stream=True,
                device=self.device,
                imgsz=self.imgsz,
                conf=self.conf_threshold,
                verbose=False
            )

            for r in results:
                if self.publish_debug_image:
                    annotated_image = r.plot()

                for box in r.boxes:
                    class_id = float(box.cls[0])
                    confidence = float(box.conf[0])

                    if confidence < self.conf_threshold:
                        continue

                    x_min, y_min, x_max, y_max = box.xyxy[0].tolist()

                    telemetry_list.extend([
                        class_id,
                        confidence,
                        x_min,
                        y_min,
                        x_max,
                        y_max
                    ])

                    class_name = r.names[int(class_id)]

                    self.get_logger().debug(
                        f"Señal: {class_name} | Confianza: {confidence*100:.1f}% | "
                        f"Región XY: [{int(x_min)}, {int(y_min)}, {int(x_max)}, {int(y_max)}]"
                    )

        except Exception as e:
            self.get_logger().error(f"Error durante la inferencia YOLO: {str(e)}")
            return

        telemetry_msg = Float32MultiArray()
        telemetry_msg.data = telemetry_list
        self.telemetry_publisher.publish(telemetry_msg)

        if self.publish_debug_image:
            try:
                out_img_msg = self.bridge.cv2_to_imgmsg(annotated_image, encoding="bgr8")
                out_img_msg.header = msg.header
                self.image_publisher.publish(out_img_msg)
            except Exception as e:
                self.get_logger().error(f"Falla en CvBridge: {str(e)}")


def main(args=None):
    rclpy.init(args=args)
    node = SignDetectorFinalNode()

    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        node.get_logger().info("Nodo finalizado por interrupción de usuario.")
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()