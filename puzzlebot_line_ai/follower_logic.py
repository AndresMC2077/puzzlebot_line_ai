#!/usr/bin/env python3

import rclpy
from rclpy.node import Node
from collections import deque, Counter

from geometry_msgs.msg import Twist
from std_msgs.msg import Float32, Float32MultiArray, Bool


class LineController(Node):
    def __init__(self):
        super().__init__("puzzlebot_decision_logic")

        # ---------------- PARÁMETROS ----------------
        self.declare_parameter("kp", 0.8)
        self.declare_parameter("kd", 0.1)
        self.declare_parameter("max_v", 0.13)
        self.declare_parameter("turn_w", 0.44)
        self.declare_parameter("track_width", 0.19) 
        
        self.declare_parameter("turn_time", 3.6) 
        self.declare_parameter("straight_time", 4.0)
        self.declare_parameter("stop_time", 2.0)
        self.declare_parameter("sign_conf_min", 0.40)
        self.declare_parameter("min_sign_area", 1500.0) 

        # --- PARÁMETROS DEL FILTRO DE RATIO (DEFORMACIÓN) ---
        self.declare_parameter("min_ratio", 0.65) # Límite inferior (muy alto/delgado)
        self.declare_parameter("max_ratio", 1.35) # Límite superior (muy ancho/aplastado)

        # --- PARÁMETROS DEL FILTRO DE MODA (ESTABILIDAD TEMPORAL) ---
        self.declare_parameter("sign_history_len", 5)  # Guardar últimos 5 frames
        self.declare_parameter("sign_min_freq", 3)     # Debe aparecer en al menos 3 de los 5 frames

        # Memoria del filtro
        self.sign_history = deque(maxlen=5)

        # Carga inicial de parámetros
        self.update_parameters()

        # ---------------- PUBLICADOR ----------------
        self.cmd_pub = self.create_publisher(Twist, "/cmd_vel", 10)

        # ---------------- SUSCRIPTORES ----------------
        self.create_subscription(Float32, "/line_error", self.line_callback, 10)
        self.create_subscription(Float32MultiArray, "/sign_telemetry", self.sign_callback, 10)
        self.create_subscription(Bool, "/zebra_detect", self.zebra_callback, 10)

        # ---------------- VARIABLES DE ESTADO ----------------
        self.line_error = 0.0
        self.last_error = 0.0
        self.derror = 0.0  
        
        self.zebra_detected = False

        self.current_signs = set()
        self.previous_signs = set()

        self.pending_turn = None
        self.turn_active = False
        
        self.turn_time_left = 0.0      
        self.straight_time_left = 0.0  
        
        self.stop_until = 0.0
        self.last_time = self.now_sec()

        # Timer de control a 20 Hz
        self.create_timer(0.05, self.control_callback)
        self.get_logger().info("Controlador Blindado: Memoria + Filtro Moda + Filtro Ratio.")

    def now_sec(self):
        return self.get_clock().now().nanoseconds / 1e9

    def update_parameters(self):
        self.kp = self.get_parameter("kp").value
        self.kd = self.get_parameter("kd").value
        self.max_v = self.get_parameter("max_v").value
        self.turn_w = self.get_parameter("turn_w").value
        self.turn_time = self.get_parameter("turn_time").value 
        self.track_width = self.get_parameter("track_width").value
        self.straight_time = self.get_parameter("straight_time").value
        self.stop_time = self.get_parameter("stop_time").value
        self.sign_conf_min = self.get_parameter("sign_conf_min").value
        self.min_sign_area = self.get_parameter("min_sign_area").value
        
        self.min_ratio = self.get_parameter("min_ratio").value
        self.max_ratio = self.get_parameter("max_ratio").value
        
        self.sign_min_freq = self.get_parameter("sign_min_freq").value
        new_len = self.get_parameter("sign_history_len").value
        if self.sign_history.maxlen != new_len:
            self.sign_history = deque(self.sign_history, maxlen=new_len)

    def zebra_callback(self, msg):
        self.zebra_detected = msg.data

    def line_callback(self, msg):
        current_error = msg.data
        self.derror = current_error - self.last_error
        self.last_error = current_error
        self.line_error = current_error

    def sign_callback(self, msg):
        data = list(msg.data)
        current_frame_signs = set()

        # 1. Extraer e inspeccionar las señales raw
        for i in range(0, len(data), 6):
            if i + 5 >= len(data):
                break

            class_id = int(round(data[i]))
            confidence = data[i + 1]
            x_min = data[i + 2]
            y_min = data[i + 3]
            x_max = data[i + 4]
            y_max = data[i + 5]

            # Cálculo geométrico para filtro de Ratio
            width = x_max - x_min
            height = y_max - y_min
            
            if height <= 0:
                continue
                
            area = width * height
            aspect_ratio = width / height

            # Filtros de Confianza, Área y Deformación (Ratio)
            if confidence >= self.sign_conf_min:
                valid_ratio = (self.min_ratio <= aspect_ratio <= self.max_ratio)
                
                # Semáforos (7,8,9) pasan directo; Señales requieren Área + Ratio de vista frontal
                if class_id in [7, 8, 9] or (area >= self.min_sign_area and valid_ratio):
                    current_frame_signs.add(class_id)

        # 2. Agregar a la memoria histórica temporal
        self.sign_history.append(current_frame_signs)

        # 3. FILTRO DE MODA (Solo acepta las estables)
        all_recent_signs = [sign for frame in self.sign_history for sign in frame]
        sign_counts = Counter(all_recent_signs)
        stable_signs = set(
            sign for sign, count in sign_counts.items() if count >= self.sign_min_freq
        )

        # 4. Procesar comportamiento con señales limpias
        lost_signs = self.previous_signs - stable_signs
        now = self.now_sec()

        if 4 in lost_signs:
            self.straight_time_left = self.straight_time

        if 0 in lost_signs:
            self.stop_until = now + self.stop_time

        if not self.turn_active:
            if 2 in stable_signs:
                self.pending_turn = "right"
            elif 3 in stable_signs:
                self.pending_turn = "left"

        self.previous_signs = stable_signs
        self.current_signs = stable_signs

    def get_speed_factor(self):
        if any(s in self.current_signs for s in [1, 5, 8]):
            return 0.5
        return 1.0

    def publish_cmd(self, linear_x, angular_z):
        twist = Twist()
        twist.linear.x = float(linear_x)
        twist.angular.z = float(angular_z)
        self.cmd_pub.publish(twist)

    def control_callback(self):
        self.update_parameters()
        now = self.now_sec()
        dt = now - self.last_time
        self.last_time = now
        
        speed_factor = self.get_speed_factor()

        # PRIORIDAD 1: Parada absoluta (Semáforo Rojo - Señal 7)
        if 7 in self.current_signs:
            self.publish_cmd(0.0, 0.0)
            return

        # PRIORIDAD 2: Parada temporal (Señal 0 - Stop)
        if now < self.stop_until:
            self.publish_cmd(0.0, 0.0)
            return

        # PRIORIDAD 3: Ejecución de giro por tiempo restante (Arco abierto)
        if self.turn_active:
            if self.turn_time_left > 0.0:
                self.turn_time_left -= dt  
                
                w = -self.turn_w if self.pending_turn == "right" else self.turn_w
                v_open_pivot = abs(w) * self.track_width 
                
                # Cinemática con entrada suave a la curva
                if self.turn_time_left > 3.2:
                    self.publish_cmd(v_open_pivot + 0.07, 0.0)
                else:
                    self.publish_cmd(v_open_pivot + 0.07, w)
                return
            else:
                self.turn_active = False
                self.pending_turn = None
                self.get_logger().info("Giro abierto completado exitosamente por tiempo seguro.")

        # PRIORIDAD 4: Iniciar el giro si pisamos la cebra y hay una maniobra en cola
        if self.zebra_detected:
            if self.pending_turn in ["right", "left"]:
                self.turn_active = True
                self.turn_time_left = self.turn_time  
                
                w = -self.turn_w if self.pending_turn == "right" else self.turn_w
                v_open_pivot = abs(w) * self.track_width
                self.publish_cmd(v_open_pivot + 0.07, w)
                return
            else:
                if self.straight_time_left > 0.0:
                    self.straight_time_left -= dt
                self.publish_cmd(self.max_v * speed_factor, 0.0)
                return

        # PRIORIDAD 5: Avanzar Recto con memoria de interrupción (Señal 4)
        if self.straight_time_left > 0.0:
            if self.straight_time_left > 0.0:
                self.straight_time_left -= dt
            self.publish_cmd(self.max_v * speed_factor, 0.0)
            return

        # PRIORIDAD 6: Seguimiento de línea estándar (Control PD)
        v = self.max_v * speed_factor
        angular = (self.kp * self.line_error) + (self.kd * self.derror)
        self.derror = 0.0  
        self.publish_cmd(v, angular)


def main(args=None):
    rclpy.init(args=args)
    node = LineController()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()