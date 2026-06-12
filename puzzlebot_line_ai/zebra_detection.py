#!/usr/bin/env python3
import rclpy
import cv2
import numpy as np

from rclpy.node import Node
from rclpy import qos
from cv_bridge import CvBridge

from sensor_msgs.msg import Image, CompressedImage
from std_msgs.msg import Bool


class ZebraDetectorNode(Node):
    def __init__(self):
        super().__init__("zebra_detector_node")
        self.get_logger().info("Nodo detector de zebra inicializado.")

        # ==========================
        # COMPONENTES GENERALES
        # ==========================

        self._cv_bridge = CvBridge()
        self._current_frame = None

        # Variable interna solicitada
        self.zebra_detect = False

        # ==========================
        # PARÁMETROS DEL DETECTOR
        # ==========================

        self.min_zebra_rectangles = 3

        self.area_min = 800
        self.area_max = 50000

        # Relación ancho / alto para considerar rectángulo horizontal
        self.aspect_ratio_min = 1.8
        self.aspect_ratio_max = 12.0

        # Qué tanto debe llenar el contorno su bounding box
        self.extent_min = 0.55

        # ROI
        self.roi_y_start_ratio = 0.60
        self.roi_y_end_ratio = 1.00
        self.roi_width_ratio = 0.80

        # ==========================
        # SUSCRIPTOR DE CÁMARA
        # ==========================

        self._img_subscriber = self.create_subscription(
            CompressedImage,
            "/video_source/compressed",
            self._on_image_received,
            qos.qos_profile_sensor_data
        )

        # ==========================
        # PUBLICADORES
        # ==========================

        self._zebra_publisher = self.create_publisher(
            Bool,
            "/zebra_detect",
            10
        )

        self._mask_publisher = self.create_publisher(
            Image,
            "/zebra_detector/binary_mask",
            10
        )

        self._debug_publisher = self.create_publisher(
            Image,
            "/zebra_detector/processed_image",
            10
        )

        # Pipeline a 20 Hz
        self.create_timer(0.05, self._execute_vision_pipeline)

    def _on_image_received(self, msg):
        """
        Recibe imagen comprimida y la convierte a imagen OpenCV BGR.
        """
        np_arr = np.frombuffer(msg.data, np.uint8)
        frame = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)

        if frame is not None:
            self._current_frame = frame

    def _get_roi(self, frame):
        """
        Extrae la región de interés inferior y central.
        """
        h, w, _ = frame.shape

        lower_y = int(h * self.roi_y_start_ratio)
        upper_y = int(h * self.roi_y_end_ratio)

        roi_width = int(w * self.roi_width_ratio)
        left_x = (w - roi_width) // 2
        right_x = left_x + roi_width

        roi = frame[lower_y:upper_y, left_x:right_x]

        return roi

    def _preprocess_image(self, roi):
        """
        Convierte a escala de grises, suaviza y binariza.
        Blanco en la máscara = regiones oscuras detectadas.
        """
        gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)

        gray = cv2.GaussianBlur(gray, (5, 5), 0)

        _, binary_mask = cv2.threshold(
            gray,
            0,
            255,
            cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU
        )

        kernel = np.ones((5, 5), np.uint8)

        binary_mask = cv2.morphologyEx(
            binary_mask,
            cv2.MORPH_OPEN,
            kernel
        )

        binary_mask = cv2.morphologyEx(
            binary_mask,
            cv2.MORPH_CLOSE,
            kernel
        )

        return binary_mask

    def _detect_zebra_rectangles(self, binary_mask):
        """
        Busca rectángulos negros horizontales en la máscara binaria.
        """
        contours, _ = cv2.findContours(
            binary_mask,
            cv2.RETR_EXTERNAL,
            cv2.CHAIN_APPROX_SIMPLE
        )

        zebra_rectangles = []

        for contour in contours:
            area = cv2.contourArea(contour)

            if area < self.area_min or area > self.area_max:
                continue

            x, y, w, h = cv2.boundingRect(contour)

            if h == 0:
                continue

            # Solo rectángulos horizontales
            if w <= h:
                continue

            aspect_ratio = w / float(h)

            if aspect_ratio < self.aspect_ratio_min:
                continue

            if aspect_ratio > self.aspect_ratio_max:
                continue

            rect_area = w * h
            extent = area / float(rect_area)

            if extent < self.extent_min:
                continue

            # Revisar que el contorno se parezca a un rectángulo
            perimeter = cv2.arcLength(contour, True)
            approx = cv2.approxPolyDP(
                contour,
                0.03 * perimeter,
                True
            )

            if len(approx) < 4 or len(approx) > 6:
                continue

            zebra_rectangles.append({
                "x": x,
                "y": y,
                "w": w,
                "h": h,
                "contour": contour,
                "area": area,
                "aspect_ratio": aspect_ratio
            })

        return zebra_rectangles

    def _execute_vision_pipeline(self):
        """
        Procesa la imagen actual y publica /zebra_detect.
        """
        if self._current_frame is None:
            return

        frame = self._current_frame.copy()

        # ==========================
        # 1. ROI
        # ==========================

        roi = self._get_roi(frame)
        debug_img = roi.copy()

        # ==========================
        # 2. PREPROCESAMIENTO
        # ==========================

        binary_mask = self._preprocess_image(roi)

        # ==========================
        # 3. DETECCIÓN DE RECTÁNGULOS
        # ==========================

        zebra_rectangles = self._detect_zebra_rectangles(binary_mask)

        self.zebra_detect = len(zebra_rectangles) >= self.min_zebra_rectangles

        # ==========================
        # 4. PUBLICAR BOOLEANO
        # ==========================

        zebra_msg = Bool()
        zebra_msg.data = self.zebra_detect
        self._zebra_publisher.publish(zebra_msg)

        # ==========================
        # 5. DEBUG VISUAL
        # ==========================

        for rect in zebra_rectangles:
            x = rect["x"]
            y = rect["y"]
            w = rect["w"]
            h = rect["h"]

            if self.zebra_detect:
                color = (0, 255, 0)
            else:
                color = (0, 255, 255)

            cv2.rectangle(
                debug_img,
                (x, y),
                (x + w, y + h),
                color,
                2
            )

        if self.zebra_detect:
            text = "ZEBRA DETECTADA"
            text_color = (0, 255, 0)
        else:
            text = "SIN ZEBRA"
            text_color = (0, 0, 255)

        cv2.putText(
            debug_img,
            text,
            (20, 35),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.9,
            text_color,
            2
        )

        cv2.putText(
            debug_img,
            f"Rectangulos: {len(zebra_rectangles)}",
            (20, 70),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 255),
            2
        )

        # ==========================
        # 6. PUBLICAR IMÁGENES DEBUG
        # ==========================

        try:
            mask_msg = self._cv_bridge.cv2_to_imgmsg(
                binary_mask,
                encoding="mono8"
            )

            debug_msg = self._cv_bridge.cv2_to_imgmsg(
                debug_img,
                encoding="bgr8"
            )

            self._mask_publisher.publish(mask_msg)
            self._debug_publisher.publish(debug_msg)

        except Exception as e:
            self.get_logger().error(
                f"Error publicando imágenes de debug: {str(e)}"
            )


def main(args=None):
    rclpy.init(args=args)

    node = ZebraDetectorNode()

    try:
        rclpy.spin(node)

    except KeyboardInterrupt:
        pass

    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()