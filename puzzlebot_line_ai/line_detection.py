#!/usr/bin/env python3
import rclpy
import cv2
import numpy as np
from rclpy.node import Node
from cv_bridge import CvBridge
from sensor_msgs.msg import Image, CompressedImage
from std_msgs.msg import Float32, Int8
from rclpy import qos

class LineDetectNode(Node):
    def __init__(self):
        super().__init__("line_detector_node")
        self.get_logger().info("Módulo de Percepción con entrada de Imagen Comprimida Inicializado.")

        # Componentes de procesamiento y conversión de imágenes
        self._cv_bridge = CvBridge()
        self._current_frame = None
        self._prev_x_pos = None
        self._last_side = None
        
        # Suscripción al nuevo flujo de cámara comprimido
        self._img_subscriber = self.create_subscription(
            CompressedImage, 
            "/video_source/compressed", 
            self._on_image_received, 
            qos.qos_profile_sensor_data
        )
        
        # Publicación del desvío calculado y el lado
        self._err_publisher = self.create_publisher(Float32, "line_error", 10)
        self._side_publisher = self.create_publisher(Int8, "line_side", 10)
        
        # Nuevos publicadores para telemetría visual en ROS
        self._mask_publisher = self.create_publisher(Image, "line_detector/binary_mask", 10)
        self._debug_publisher = self.create_publisher(Image, "line_detector/processed_image", 10)
        
        # Frecuencia de ejecución del pipeline (Cada 0.05 segundos = 20 Hz)
        self.create_timer(0.05, self._execute_vision_pipeline)

    def _on_image_received(self, msg):
        """Captura, descomprime y convierte el flujo entrante sin usar CvBridge."""
        np_arr = np.frombuffer(msg.data, np.uint8)
        self._current_frame = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)

    def _execute_vision_pipeline(self):
        """Procesa el cuadro actual y publica tanto los datos numéricos como los visuales."""
        if self._current_frame is None:
            return

        work_img = self._current_frame.copy()
        h, w, _ = work_img.shape
        
        # 1. EXTRACCIÓN DE LA FRANJA DE TRABAJO (ROI)
        lower_y, upper_y = int(h * 0.6), int(h * 1.0)
        roi_width_ratio = 0.80
        roi_width = int(w * roi_width_ratio)
        left_x = (w - roi_width) // 2
        right_x = left_x + roi_width
        cropped_zone = work_img[lower_y:upper_y, left_x:right_x]
        roi_w = cropped_zone.shape[1]
        mid_x = roi_w // 2

        # 2. TRATAMIENTO DE IMAGEN Y SEGMENTACIÓN DINÁMICA
        gray_scale = cv2.cvtColor(cropped_zone, cv2.COLOR_BGR2GRAY)
        smoothed = cv2.GaussianBlur(gray_scale, (5, 5), 0)
        
        # --- OTSU CON THRESHOLD CLAMPING ---
        # Calculamos el umbral de Otsu sin aplicarlo directamente
        otsu_thr, _ = cv2.threshold(smoothed, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        
        # Saturamos el umbral al rango seguro [55, 67] para ignorar sombras y reflejos
        safe_thr = max(55, min(otsu_thr, 67))
        
        # Aplicamos la binarización definitiva con el umbral saturado
        _, binary_mask = cv2.threshold(smoothed, safe_thr, 255, cv2.THRESH_BINARY_INV)

        # 3. ANÁLISIS MORFOLÓGICO Y FILTRADO
        shapes, _ = cv2.findContours(binary_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        cutoff_area = 500
        valid_spots = []

        # Extraer coordenadas de elementos que superen el tamaño mínimo
        for component in shapes:
            if cv2.contourArea(component) > cutoff_area:
                moments = cv2.moments(component)
                if moments['m00'] > 0:
                    cx = int(moments['m10'] / moments['m00'])
                    valid_spots.append({'x_pos': cx, 'geometry': component})

        # --- LÓGICA CONDICIONADA AL CONTORNO VÁLIDO ---
        if valid_spots:
            # Establecer punto de referencia (historial o centro)
            base_ref = self._prev_x_pos if self._prev_x_pos is not None else mid_x

            # Buscar la estructura con menor desviación horizontal relativa
            best_match = min(valid_spots, key=lambda item: abs(item['x_pos'] - base_ref))
            target_x = best_match['x_pos']

            # Restricción de desplazamiento abrupto por cuadro (máximo 20% del ancho)
            max_allowable_step = int(roi_w * 0.20)
            if self._prev_x_pos is not None and abs(target_x - self._prev_x_pos) > max_allowable_step:
                direction = 1 if (target_x - self._prev_x_pos) > 0 else -1
                target_x = self._prev_x_pos + (direction * max_allowable_step)

            self._prev_x_pos = target_x

            # 4. DETERMINACIÓN DEL ERROR ASIMÉTRICO NORMALIZADO [-1.0, 1.0]
            normalized_deviation = float(target_x - mid_x) / (roi_w / 2.0)

            # Actualizar el último lado detectado
            if normalized_deviation > 0:
                self._last_side = 1
            elif normalized_deviation < 0:
                self._last_side = -1

            # --- ELEMENTOS GRÁFICOS DE DEPURACIÓN ---
            cv2.drawContours(cropped_zone, [best_match['geometry']], -1, (255, 0, 255), 2)
            cv2.circle(cropped_zone, (target_x, (upper_y - lower_y) // 2), 7, (255, 255, 0), -1)
            
            # 5. PUBLICACIÓN DE DATOS (Solo si hay contorno válido)
            outbound_msg = Float32()
            outbound_msg.data = normalized_deviation
            self._err_publisher.publish(outbound_msg)

            if self._last_side is not None:
                side_msg = Int8()
                side_msg.data = int(self._last_side)
                self._side_publisher.publish(side_msg)
        else:
            # Sin contornos válidos: se pierde el historial visual, pero no se publica error/lado.
            self._prev_x_pos = None

        # Resaltado de la línea central de la imagen (Depuración)
        cv2.line(cropped_zone, (mid_x, 0), (mid_x, upper_y - lower_y), (0, 165, 255), 2)

        try:
            # Publicar las imágenes  (Siempre activas para monitorear)
            mask_msg = self._cv_bridge.cv2_to_imgmsg(binary_mask, encoding="mono8")
            self._mask_publisher.publish(mask_msg)
            
            debug_msg = self._cv_bridge.cv2_to_imgmsg(cropped_zone, encoding="bgr8")
            self._debug_publisher.publish(debug_msg)
            
        except Exception as e:
            self.get_logger().error(f"Fallo al empaquetar imágenes para ROS: {str(e)}")

def main(args=None):
    rclpy.init(args=args)
    node = LineDetectNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()

if __name__ == '__main__':
    main()