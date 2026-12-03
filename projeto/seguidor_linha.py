import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy
from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry
from sensor_msgs.msg import CompressedImage
from cv_bridge import CvBridge
from robcomp_interfaces.msg import TaginfoArray
import numpy as np
import cv2
from projeto.visao import AvisosTags, registro_vistos, normalizar_id


class SeguidorLinha(Node):
    def __init__(self, tag_alvo_id=200, node='seguidor_linha_node'):
        super().__init__(node)
        self.avisos_tags = AvisosTags()

        self.timer = None
        self.robot_state = 'done'
        self.state_machine = {
            'seguir': self.seguir,
            'ir_para_tag': self.ir_para_tag,
            'stop': self.stop,
            'done': self.done,
        }
        self.periodo = 0.05

        # ===== tag =====
        self.tag_alvo_id = normalizar_id(tag_alvo_id)
        self.id_tag_inicial = normalizar_id(tag_alvo_id)
        self.modo_retorno = False
        self.distancia_deteccao_tag = 2.0
        self.distancia_max_tag = 0.50
        self.leituras_confirmar_deteccao = 3
        self.tags_vistas = []

        # ===== visão =====
        self.amarelo_lower = np.array([20, 70, 70])
        self.amarelo_upper = np.array([40, 255, 255])
        self.topo_roi = 0.66
        self.fundo_roi = 1.0
        self.pe_traco = 0.25                    # era 0.30 — mais foco no pé
        self.kernel = np.ones((3, 3), np.uint8)
        self.kernel_fechar = np.ones((5, 5), np.uint8)

        # ===== controle =====
        self.vel_linear = 0.30
        self.kp = 0.7
        self.kp_curva = 0.9
        self.max_rot = 0.80
        self.fator_curva = 0.55
        self.suavizacao = 0.20                  # era 0.30 — mais reativo
        self.kd = 0.12
        self.max_delta_rot = 0.30               # era 0.15 — gira mais rápido
        self.vel_min_curva = 0.35               # era 0.45 — freia mais na curva
        self.max_acel = 0.03                    # era 0.01
        self.tempo_largada = 3.0
        self.vel_largada = 0.30
        self.max_acel_largada = 0.015

        # ===== busca =====
        self.vel_busca = 0.4
        self.vel_busca_frente = 0.14
        self.tolerancia_busca = 0.3
        self.vel_busca_inicial_retorno = 0.35
        self.tempo_imagem_maxima = 0.5

        # ===== ir_para_tag =====
        self.kp_tag = 0.6
        self.vel_tag = 0.20
        self.erro_ang_tag_freia = 0.3
        self.erro_ang_tag_parado = 0.7
        self.tolerancia_perder_tag = 0.5

        # ===== cruzamento — MAIS CONSERVADOR =====
        # Precisa ser 3.5x mais largo que a linha normal (era 2.2x).
        self.fator_largura_cruzamento = 3.5
        self.margem_braco = 2.0                 # usado só na visualização agora
        self.linhas_continuacao = 3
        # NOVO: se muitas linhas forem "largas", é curva (não cruzamento).
        self.max_linhas_largas_para_cruzamento = 8
        self.tempo_ultimo_cruzamento = None

        # ===== retorno =====
        self.leituras_confirmar_tag_inicial = 2
        self.distancia_minima_antes_tag = 0.0
        self.tempo_max_retorno = 180.0
        self.passo_maximo = 0.15
        # NOVO: para ao voltar ao ponto de partida (medido por odom).
        self.tolerancia_retorno_inicio = 1.0
        self.posicao_odom = None
        self.posicao_inicio_odom = None
        self.posicao_anterior_odom = None
        self.distancia_percorrida = 0.0
        self.inicio_retorno = None

        self.twist = Twist()
        self.bridge = CvBridge()
        self.erro = None
        self.cx_linha = None
        self.cx_linha_anterior = None
        self.cy_linha = None
        self.cruzamento = False
        self.linhas_largas = []
        self.w = None
        self.resultado = None
        self.tempo_ultima_imagem = None
        self.imagem_pronta = False
        self._zerar_controle()

        self.cmd_vel_pub = self.create_publisher(Twist, 'cmd_vel', 10)
        self.create_subscription(
            CompressedImage, '/camera/image_raw/compressed',
            self.image_callback,
            QoSProfile(depth=10, reliability=ReliabilityPolicy.BEST_EFFORT))
        self.create_subscription(
            TaginfoArray, '/tag_list', self.tag_callback, 10)
        self.create_subscription(
            Odometry, '/odom', self.odom_callback, 10)

    def agora(self):
        return self.get_clock().now().nanoseconds / 1e9

    def _zerar_controle(self):
        self.inicio_acao = None
        self.erro_filtrado = None
        self.rot_anterior = 0.0
        self.vel_anterior = 0.0
        self.lado_ultimo = 1
        self.tempo_ultima_linha = None
        self.ultimo_twist = Twist()
        self.tag_detectada = False
        self.leituras_tag_detectada = 0
        self.tag_atual = None
        self.tempo_ultimo_tag = None
        self._ultimo_log = {}

    def reset(self):
        self.twist = Twist()
        self.robot_state = 'seguir'
        self.resultado = None
        self.erro = None
        self.cx_linha = None
        self.imagem_pronta = False
        self.tempo_ultima_imagem = None
        self.inicio_retorno = None
        self._zerar_controle()
        if self.timer is None:
            self.timer = self.create_timer(self.periodo, self.control)
        print(f'[SEGUIDOR] Seguindo linha '
              f'({"volta" if self.modo_retorno else "ida"}).')

    def iniciar_retorno(self, tag_id=None):
        """Volta pela linha até a tag final (`tag_id`), aproximando-se dela
        do mesmo jeito que na ida faz com a tag de entrada."""
        self.modo_retorno = True
        self.tag_alvo_id = (normalizar_id(tag_id) if tag_id is not None
                            else self.id_tag_inicial)
        self.reset()
        self.inicio_retorno = self.agora()
        self.distancia_percorrida = 0.0
        self.posicao_anterior_odom = None
        print(f'[SEGUIDOR] Retorno pela linha até a tag {self.tag_alvo_id} '
              f'(para a {self.distancia_max_tag:.2f}m dela; '
              f'timeout {self.tempo_max_retorno:.0f}s).')

    def log(self, chave, texto, intervalo=1.0):
        agora = self.agora()
        if agora - self._ultimo_log.get(chave, -1e9) >= intervalo:
            print(texto)
            self._ultimo_log[chave] = agora

    # ------------------------------------------------------------------
    def odom_callback(self, msg):
        nova = (msg.pose.pose.position.x, msg.pose.pose.position.y)
        if self.posicao_inicio_odom is None:
            self.posicao_inicio_odom = nova
        if self.posicao_anterior_odom is not None:
            dx = nova[0] - self.posicao_anterior_odom[0]
            dy = nova[1] - self.posicao_anterior_odom[1]
            passo = np.hypot(dx, dy)
            if passo < self.passo_maximo:
                self.distancia_percorrida += passo
            else:
                self.posicao_inicio_odom = (
                    self.posicao_inicio_odom[0] + dx,
                    self.posicao_inicio_odom[1] + dy)
                self.get_logger().warn(
                    f'Salto da odometria de {passo:.2f} m: compensado.')
        self.posicao_anterior_odom = nova
        self.posicao_odom = nova

    def tag_callback(self, msg):
        self.avisos_tags.observar(msg.tags)
        self.tags_vistas = [(normalizar_id(t.id), float(t.distance),
                             int(t.center.x), int(t.center.y)) for t in msg.tags]
        if (self.tag_alvo_id is None or self.tag_detectada or
                self.robot_state in ('stop', 'done')):
            return

        tag_alvo = None
        for tid, td, cx, cy in self.tags_vistas:
            if tid == normalizar_id(self.tag_alvo_id) and td > 0:
                tag_alvo = (td, cx, cy)
                break
        if tag_alvo is None:
            self.leituras_tag_detectada = 0
            return

        # Na volta, a tag final é tratada igual à tag de entrada na ida:
        # segue a linha, a 2 m vai até a tag e para perto dela.
        if (self.modo_retorno and
                self.distancia_percorrida < self.distancia_minima_antes_tag):
            return

        td, cx, cy = tag_alvo
        self.tag_atual = tag_alvo
        self.tempo_ultimo_tag = self.agora()
        self.log('tag', f'[SEGUIDOR] Tag {self.tag_alvo_id} a {td:.2f}m '
                 f'(estado={self.robot_state})', 0.5)

        if self.robot_state == 'seguir' and td <= self.distancia_deteccao_tag:
            self.leituras_tag_detectada += 1
            if self.leituras_tag_detectada >= self.leituras_confirmar_deteccao:
                print(f'[SEGUIDOR] Tag {self.tag_alvo_id} a {td:.2f}m. '
                      'Indo para a tag.')
                self.robot_state = 'ir_para_tag'
                self.rot_anterior = 0.0
                self.vel_anterior = 0.0
        else:
            self.leituras_tag_detectada = 0

        if td <= self.distancia_max_tag and not self.tag_detectada:
            print(f'[SEGUIDOR] Tag {self.tag_alvo_id} próxima: {td:.2f}m. Parando.')
            self.tag_detectada = True

    def image_callback(self, msg):
        if len(msg.data) == 0:
            return
        try:
            bgr = self.bridge.compressed_imgmsg_to_cv2(msg, 'bgr8')
        except Exception:
            return
        if bgr is None or bgr.size == 0:
            return

        agora = self.agora()
        self.tempo_ultima_imagem = agora
        if not self.imagem_pronta:
            self.imagem_pronta = True
            self.inicio_acao = agora
            self.vel_anterior = 0.0

        altura, largura = bgr.shape[:2]
        self.w = largura / 2
        hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
        mascara = cv2.inRange(hsv, self.amarelo_lower, self.amarelo_upper)
        mascara = cv2.morphologyEx(mascara, cv2.MORPH_OPEN, self.kernel)
        mascara = cv2.morphologyEx(mascara, cv2.MORPH_CLOSE, self.kernel_fechar)
        y_topo = int(altura * self.topo_roi)
        y_fundo = int(altura * self.fundo_roi)
        mascara[:y_topo, :] = 0
        mascara[y_fundo:, :] = 0

        self.cx_linha_anterior = self.cx_linha
        self.erro = None
        self.cx_linha = None
        self.cy_linha = None
        contornos, _ = cv2.findContours(mascara, cv2.RETR_EXTERNAL,
                                        cv2.CHAIN_APPROX_SIMPLE)
        area_minima = max(40, int(altura * largura * 0.0004))
        contornos = [c for c in contornos if cv2.contourArea(c) >= area_minima]
        self.cruzamento = False
        self.linhas_largas = []
        if contornos:
            def pontuacao(c):
                _, y, _, h = cv2.boundingRect(c)
                return (y + h) + 0.001 * cv2.contourArea(c)

            traco = max(contornos, key=pontuacao)
            _, y, _, h = cv2.boundingRect(traco)
            componente = np.zeros_like(mascara)
            cv2.drawContours(componente, [traco], -1, 255, thickness=-1)

            reto = self._centro_no_cruzamento(componente, y, y + h)
            if reto is not None:
                self.cx_linha, self.cy_linha = reto
                self.cruzamento = True
                self.tempo_ultimo_cruzamento = agora
            else:
                y_pe = int(y + h * (1.0 - self.pe_traco))
                ys, xs = np.nonzero(componente[y_pe:y + h, :])
                if len(xs) == 0:
                    ys, xs = np.nonzero(componente)
                    y_pe = 0
                self.cx_linha = float(np.mean(xs))
                self.cy_linha = int(y_pe + np.mean(ys))
            self.erro = (self.w - self.cx_linha) / self.w

        visual = bgr.copy()
        cv2.line(visual, (int(self.w), 0), (int(self.w), altura), (255, 0, 0), 2)
        cv2.line(visual, (0, y_topo), (largura, y_topo), (0, 165, 255), 2)
        for yl in self.linhas_largas:
            cv2.line(visual, (0, yl), (largura, yl), (255, 0, 255), 1)
        if self.cruzamento:
            cv2.putText(visual, 'CRUZAMENTO: reto', (10, 50),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 0, 255), 2)
        if self.cx_linha is not None:
            cv2.circle(visual, (int(self.cx_linha), self.cy_linha), 7,
                       (0, 0, 255), -1)
        for tid, td, cx, cy in self.tags_vistas:
            cor = ((0, 255, 0) if tid == normalizar_id(self.tag_alvo_id)
                   else (255, 0, 255))
            cv2.circle(visual, (cx, cy), 8, cor, -1)
            cv2.putText(visual, f'id={tid} d={td:.2f}m', (cx + 12, cy - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, cor, 2)
        erro_texto = '--' if self.erro is None else f'{self.erro:+.2f}'
        cv2.putText(visual, f'{self.robot_state} erro={erro_texto}', (10, 25),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        self.avisos_tags.desenhar(visual)
        cv2.imshow('Camera - Segue Linha', visual)
        cv2.imshow('Mascara Amarela', mascara)
        registro_vistos.desenhar()
        cv2.waitKey(1)

    def _centro_no_cruzamento(self, componente, y_ini, y_fim):
        """Retorna o centro do trecho RETO se for cruzamento real (+ ou T com
        continuação); None se for linha normal ou curva."""
        sub = componente[y_ini:y_fim] > 0
        tem = sub.any(axis=1)
        if tem.sum() < 4:
            return None
        larg = sub.sum(axis=1).astype(float)
        largura_img = sub.shape[1]
        xmin = np.argmax(sub, axis=1)
        xmax = largura_img - 1 - np.argmax(sub[:, ::-1], axis=1)
        centro = (xmin + xmax) / 2.0

        largura_linha = max(6.0, float(np.percentile(larg[tem], 30)))
        larga = (tem &
                 (larg > self.fator_largura_cruzamento * largura_linha) &
                 (larg > 0.10 * largura_img))
        if not larga.any():
            return None

        # NOVO: se muitas linhas são largas, é curva gradual, não braço horizontal.
        if int(np.sum(larga)) > self.max_linhas_largas_para_cruzamento:
            return None

        fina = tem & ~larga
        idx_largas = np.nonzero(larga)[0]
        topo_braco, base_braco = idx_largas.min(), idx_largas.max()
        abaixo = fina & (np.arange(len(tem)) > base_braco)
        acima = fina & (np.arange(len(tem)) < topo_braco)

        # NOVO: cruzamento só existe se tem linha continuando ACIMA.
        # Dead-end T não é cruzamento -> foot centroid vai virar para o braço.
        if not acima.any():
            return None

        if abaixo.any():
            ref = float(np.median(centro[abaixo]))
        elif self.cx_linha_anterior is not None:
            ref = self.cx_linha_anterior
        else:
            ref = largura_img / 2.0

        # NOVO: alinhamento apertado (1.0× largura, era 1.5×) — em curva o
        # topo do traço desloca mais que isso e o check falha corretamente.
        alinhada = np.abs(centro - ref) < 1.0 * largura_linha
        continua_reto = int((acima & alinhada).sum()) >= self.linhas_continuacao
        if not continua_reto:
            return None

        self.linhas_largas = [int(y_ini + i) for i in idx_largas[::4]]
        finas = np.nonzero(fina)[0]
        if len(finas) == 0:
            return float(ref), int(y_ini + (topo_braco + base_braco) / 2)
        perto = finas[np.abs(centro[finas] - ref) < 5 * largura_linha]
        if len(perto) == 0:
            perto = finas
        return (float(np.median(centro[perto])),
                int(y_ini + np.median(perto)))

    def seguir(self):
        agora = self.agora()
        if (self.tempo_ultima_imagem is None or
                agora - self.tempo_ultima_imagem > self.tempo_imagem_maxima):
            self.twist = Twist()
            self.vel_anterior = 0.0
            self.rot_anterior = 0.0
            self.erro_filtrado = None
            self.log('imagem', '[SEGUIDOR] Imagem atrasada; parado.')
            return

        if (not self.modo_retorno and self.inicio_acao is not None and
                agora - self.inicio_acao < self.tempo_largada):
            vel = min(self.vel_largada, self.vel_anterior + self.max_acel_largada)
            self.vel_anterior = vel
            self.twist = Twist()
            self.twist.linear.x = vel
            self.rot_anterior = 0.0
            self.ultimo_twist = self.twist
            self.tempo_ultima_linha = agora
            return

        if self.erro is None:
            if (self.tempo_ultima_linha is not None and
                    agora - self.tempo_ultima_linha < self.tolerancia_busca):
                self.twist = self.ultimo_twist
                return
            self.twist = Twist()
            if self.modo_retorno and self.tempo_ultima_linha is None:
                self.twist.angular.z = (self.lado_ultimo *
                                        self.vel_busca_inicial_retorno)
                self.vel_anterior = 0.0
            else:
                self.twist.linear.x = self.vel_busca_frente
                self.twist.angular.z = self.lado_ultimo * self.vel_busca
                self.vel_anterior = self.vel_busca_frente
            self.erro_filtrado = None
            self.rot_anterior = self.twist.angular.z
            self.log('busca', '[SEGUIDOR] Linha perdida; buscando.', 2.0)
            return

        self.tempo_ultima_linha = agora

        if self.erro_filtrado is None:
            self.erro_filtrado = self.erro
        erro_anterior = self.erro_filtrado
        self.erro_filtrado = (self.suavizacao * self.erro_filtrado +
                              (1 - self.suavizacao) * self.erro)
        e = self.erro_filtrado
        derivada = (e - erro_anterior) / self.periodo

        rot = self.kp * e + self.kp_curva * e * abs(e) + self.kd * derivada
        rot = max(-self.max_rot, min(self.max_rot, rot))
        variacao = rot - self.rot_anterior
        variacao = max(-self.max_delta_rot, min(self.max_delta_rot, variacao))
        rot = self.rot_anterior + variacao
        self.rot_anterior = rot
        if abs(rot) > 0.05 and not self.cruzamento:
            self.lado_ultimo = 1 if rot > 0 else -1

        vel = self.vel_linear * max(self.vel_min_curva,
                                    1 - self.fator_curva * abs(e))
        if vel > self.vel_anterior + self.max_acel:
            vel = self.vel_anterior + self.max_acel
        self.vel_anterior = vel

        self.twist = Twist()
        self.twist.angular.z = rot
        self.twist.linear.x = vel
        self.ultimo_twist = self.twist

    def ir_para_tag(self):
        agora = self.agora()
        if (self.tempo_ultimo_tag is None or
                agora - self.tempo_ultimo_tag > self.tolerancia_perder_tag or
                self.tag_atual is None):
            self.twist = Twist()
            self.twist.angular.z = self.lado_ultimo * 0.3
            return
        td, cx, _ = self.tag_atual
        if td <= self.distancia_max_tag:
            self.twist = Twist()
            return
        w = self.w or 320.0
        erro = (w - cx) / w
        if abs(erro) > 0.05:
            self.lado_ultimo = 1 if erro > 0 else -1
        rot = max(-self.max_rot, min(self.max_rot, self.kp_tag * erro))
        if abs(erro) > self.erro_ang_tag_parado:
            vel = 0.0
        elif abs(erro) > self.erro_ang_tag_freia:
            vel = self.vel_tag * 0.4
        else:
            vel = self.vel_tag
        if td < 0.50:
            vel = min(vel, 0.08)
        self.twist = Twist()
        self.twist.linear.x = vel
        self.twist.angular.z = rot
        self.log('ir_tag', f'[SEGUIDOR] ir_para_tag: td={td:.2f}m '
                 f'erro={erro:+.2f} vel={vel:.2f}', 0.5)

    def stop(self):
        self.twist = Twist()
        print(f'[SEGUIDOR] Parando: {self.resultado}')
        if self.timer is not None:
            self.timer.cancel()
            self.destroy_timer(self.timer)
        self.timer = None
        self.robot_state = 'done'

    def done(self):
        self.twist = Twist()

    def _distancia_ate_inicio(self):
        """Distância até a posição onde o robô partiu (odom)."""
        if self.posicao_odom is None or self.posicao_inicio_odom is None:
            return None
        return float(np.hypot(
            self.posicao_odom[0] - self.posicao_inicio_odom[0],
            self.posicao_odom[1] - self.posicao_inicio_odom[1]))

    def control(self):
        if not self.imagem_pronta:
            self.twist = Twist()
            self.log('espera', '[SEGUIDOR] Aguardando a primeira imagem; parado.',
                     2.0)
            self.cmd_vel_pub.publish(self.twist)
            return

        if self.modo_retorno and self.robot_state not in ('stop', 'done'):
            agora = self.agora()
            if (self.inicio_retorno is not None and
                    agora - self.inicio_retorno > self.tempo_max_retorno):
                print('[SEGUIDOR] Tempo máximo de retorno atingido.')
                self.resultado = 'tempo_esgotado_retorno'
                self.robot_state = 'stop'
            elif self.tag_detectada:
                # Chegou perto da tag final (mesmo resultado esperado pelo
                # projeto para ir soltar o creeper).
                self.resultado = 'tag_inicial'
                self.robot_state = 'stop'
        elif (self.tag_detectada and
              self.robot_state not in ('stop', 'done')):
            self.resultado = 'entrada_labirinto'
            self.robot_state = 'stop'

        self.state_machine[self.robot_state]()
        self.cmd_vel_pub.publish(self.twist)


def main(args=None):
    rclpy.init(args=args)
    node = SeguidorLinha()
    node.reset()
    try:
        while rclpy.ok() and node.robot_state != 'done':
            rclpy.spin_once(node, timeout_sec=0.1)
    except KeyboardInterrupt:
        pass
    finally:
        node.cmd_vel_pub.publish(Twist())
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
        cv2.destroyAllWindows()


if __name__ == '__main__':
    main()