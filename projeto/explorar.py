import sys
import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, DurabilityPolicy
from geometry_msgs.msg import Twist
from nav_msgs.msg import OccupancyGrid
from sensor_msgs.msg import LaserScan, CompressedImage
from robcomp_interfaces.msg import TaginfoArray
from cv_bridge import CvBridge
import numpy as np
import cv2
from projeto.visao import AvisosTags, registro_vistos
from projeto.mapa import Mapa
from projeto.amcl import PoseMapa
from projeto.visao import DetectorCreeper, normalizar_id
from projeto.garra import Garra


# ----------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------
def _opcional(valor):
    """None ou '' -> None; senão normaliza como ID ROS."""
    if valor is None:
        return None
    v = str(valor).strip()
    if v == '':
        return None
    return normalizar_id(v)


def _normalizar_cor(valor):
    if not valor:
        return None
    cores = {
        'vermelho': 'Vermelho', 'azul': 'Azul', 'verde': 'Verde',
        'red': 'Vermelho', 'blue': 'Azul', 'green': 'Verde',
    }
    return cores.get(str(valor).strip().lower(), str(valor).strip())


def _parse_bool(texto, default=False):
    if isinstance(texto, bool):
        return texto
    if texto is None:
        return default
    return str(texto).strip().lower() in ('1', 'true', 'yes', 'on', 'sim')


# ----------------------------------------------------------------------
# Nó principal
# ----------------------------------------------------------------------
class Explorar(Node, PoseMapa, Garra):
    def __init__(self, node='explorar_node', id_alvo=None, cor_alvo=None,
                 modo_fisico=False, id_tag_secreta=None, id_tag_saida=None,
                 usar_area_rota=True):
        print('[DEBUG][__init__] iniciando...')
        super().__init__(node)
        self.avisos_tags = AvisosTags()

        # ------------------------------------------------------------------
        # Passo 1: parâmetros ROS podem sobrescrever os argumentos do
        # construtor (via launch ou `--ros-args -p chave:=valor`).
        # ------------------------------------------------------------------
        id_alvo = self._param_str(
            'id_alvo', '' if id_alvo is None else str(id_alvo))
        cor_alvo = self._param_str(
            'cor_alvo', '' if cor_alvo is None else str(cor_alvo))
        modo_fisico = self._param_bool('modo_fisico', bool(modo_fisico))
        id_tag_secreta = self._param_str(
            'id_tag_secreta',
            '' if id_tag_secreta is None else str(id_tag_secreta))
        id_tag_saida = self._param_str(
            'id_tag_saida',
            '' if id_tag_saida is None else str(id_tag_saida))
        usar_area_rota = self._param_bool(
            'usar_area_rota', bool(usar_area_rota))
        garra_delay = self._param_float('garra_delay', 1.0)

        self.id_alvo = _opcional(id_alvo)
        self.cor_alvo = _normalizar_cor(cor_alvo)
        self.modo_fisico = bool(modo_fisico)
        self.id_tag_secreta = _opcional(id_tag_secreta)
        self.id_tag_saida = _opcional(id_tag_saida)
        # Passo 2: se False, a máscara `area_rota` deixa de restringir a
        # exploração (default seguro para labs desconhecidos).
        self.usar_area_rota = bool(usar_area_rota)

        PoseMapa.__init__(self)
        Garra.__init__(self, delay=garra_delay)

        print(f'[DEBUG][__init__] creeper alvo: id={self.id_alvo} '
              f'cor={self.cor_alvo} fisico={self.modo_fisico}; '
              f'tag secreta={self.id_tag_secreta}; '
              f'tag saída={self.id_tag_saida}; '
              f'usar_area_rota={self.usar_area_rota}; '
              f'garra_delay={garra_delay:.2f}s')
        if not self.usar_area_rota:
            print('[DEBUG][__init__] AVISO: máscara area_rota DESATIVADA '
                  '(exploração irrestrita). Ative com '
                  'usar_area_rota:=true se tiver calibrado para o seu lab.')

        # ------------------------------------------------------------------
        # Estado da máquina
        # ------------------------------------------------------------------
        self.timer = None
        self.robot_state = 'done'
        self.state_machine = {
            'varrer_inicio': self.varrer_inicio,
            'girar': self.girar,
            'planejar': self.planejar,
            'seguir': self.seguir,
            'recuar': self.recuar,
            'ir_para_objetivo': self.voltar,
            'varrer_saida': self.varrer_saida,
            'pegar_creeper': self.pegar_creeper,
            'buscar_saida': self.buscar_saida,
            'stop': self.stop,
            'done': self.done,
        }

        self.periodo = 0.1
        self.twist = Twist()
        self.bridge = CvBridge()
        self.mapa = Mapa()
        self.mapa.penalidade_visita = 10.0
        self._raio_robo_original = self.mapa.raio_robo
        self.detector = DetectorCreeper()

        # ===== velocidades =====
        self.vel_max = 0.24
        self.vel_lenta = 0.12
        self.vel_giro_inicial = 0.4
        self.vel_varredura = 0.4
        self.tempo_varredura_max = 80.0
        self.vel_recuo = 0.16
        self.tempo_recuo = 1.0
        self.voltas_iniciais = 1.0
        self.tempo_maximo_giro_inicial = 45.0
        self.tempo_maximo_exploracao = 1800.0

        # ===== controle angular =====
        self.kp_ang = 1.2
        self.max_rot = 0.4
        self.ang_girar_parado = 0.3

        # ===== caminho / alvo =====
        self.lookahead = 0.15
        self.tolerancia_ponto = 0.10
        self.tolerancia_alvo = 0.12
        self.tempo_replanejar = 1.0
        self.tempo_maximo_alvo = 40.0
        self.raio_proibido = 0.15
        self.raio_maximo = 4.0

        # ===== objetivo dinâmico (substitui FIM heurístico) =====
        # `fim` é recalculado dinamicamente via `_escolher_fim_dinamico()`.
        # `tolerancia_fim` e `raio_fim_permitido` continuam sendo usados
        # em `voltar()` e em `calcular_plano()` respectivamente.
        self.fim = None
        self.tolerancia_fim = 0.20
        self.raio_fim_permitido = 0.5

        # ===== área de exploração =====
        self.margem_atras = 0.20
        self.limite_esquerda = 0.7
        self.frente_proibida = -0.20
        self.mostrar_area_cortada = True

        # Grade de quadrantes
        self.grade_pronta = False
        self.yaw_grade = 0.0
        self.yaw_grade_mundo = 0.0
        self.lado_quadrado = 0.60
        self.origem_grade = None
        self.inicio_calibracao_grade = None
        self.ultima_amostra_orientacao_grade = 0.0
        self.amostras_orientacao_grade = []
        self.quadrado_atual = (0, 0)
        self.quadrado_alvo = None
        self.quadrados_visitados = set()
        self.quadrados_visitados_geometria = []
        self.quadrados_pendentes = set()
        self.quadrados_origens = {}
        self.penalidade_quadrante_explorado = 25.0
        self.penalidade_retorno_quadrante = 1000.0
        self._last_frontier_debug = 0.0
        self._last_neighbor_debug = 0.0
        self._last_grade_debug = 0.0

        # ===== partida travada =====
        self.partida = None
        self.yaw_partida = 0.0

        # ===== busca de saída (fallback pós-FIM) =====
        self.buscar_saida_ativo = False

        # ===== creeper visto durante a varredura inicial =====
        self.creeper_visto_inicio = None
        self.creeper_visto_inicio_tempo = 0.0

        # ===== captura / falha do creeper =====
        self.creeper_falhou = False
        self.tentativas_creeper = 0
        self.max_tentativas_creeper = 10
        self.tempo_inicio_aproximar = None
        self.tempo_max_aproximar = 30.0

        # Passo 4: aguardo não-bloqueante da garra nas fases dedicadas
        self._garra_wait_inicio = None
        self._garra_wait_timeout = 15.0

        # ===== laser =====
        self.meia_largura = 0.10
        self.dist_parada = 0.14
        self.dist_lenta = 0.30
        self.deslocamento_minimo = 0.03
        self.tempo_travado = 3.0

        # ===== creeper =====
        # Só entra em pegar_creeper quando o creeper alvo está a no máximo
        # esta distância (m). A câmera Raspberry Pi V2.1 enxerga a tag de
        # longe; ativar de longe fazia o robô ir reto e bater nas paredes.
        self.dist_ativar_creeper = 0.60
        self.fov_camera = 62.0
        self.creeper = None
        self.creeper_alvo = None
        self.creeper_capturado = False
        self.tag_secreta_lida = False
        self.tag_secreta_info = None
        self.tag_saida_atual = None
        self.tempo_ultimo_saida = None
        self.tags_list = []
        self.tempo_ultimo_creeper = None
        self.fase_creeper = None
        self.pose_inicio_aprox = None
        self.yaw_inicio_aprox = 0.0
        self.dist_alvo_creeper = 0.0
        self._ultimo_log_deteccao = 0.0

        # ===== quinas =====
        self.quinas_varridas = []
        self.quina_atual = None
        self.tipo_alvo_atual = None

        # ===== varredura (giro 360°) =====
        self.angulo_varredura = 0.0
        self.yaw_varredura_anterior = 0.0
        self.angulo_varredura_inicial = 0.0
        self.yaw_varredura_inicial_anterior = None
        self._last_inicio_spin_log = 0.0

        # ===== ajustes da captura =====
        self.dist_final_creeper = 0.07
        self.kp_ang_tag = 0.7
        self.max_rot_creeper = 0.05
        self.tolerancia_perder_alvo = 1.5
        self.vel_max_aprox = 0.20
        self.freio_laser_lento = 0.25
        self.freio_laser_parado = 0.10
        # ===== avanço final =====
        # Reduzido de 0,15 m -> 0,075 m: o avanço anterior ultrapassava a
        # posição da tag (o robô parava a 0,12 m dela) e empurrava o creeper.
        self.avanco_final_creeper = 0.075
        self.vel_avanco_final = 0.05
        self.tempo_max_avanco_final = 6.0
        self.freio_avanco_final = 0.07
        self.pose_inicio_avanco_final = None
        self.yaw_inicio_avanco_final = 0.0
        self.tempo_inicio_avanco_final = None

        # ===== visualização =====
        self.mostrar = True
        self.janela_creeper = 'Camera - Pega Creeper'

        self.scan_ranges = None
        self.scan_angulos = None
        self.resultado = None
        self._last_state = None
        self._last_map_log = 0.0
        self._last_scan_log = 0.0
        self.w = None

        print(f'[DEBUG][__init__] tempo_maximo_exploracao={self.tempo_maximo_exploracao}s')
        print(f'[DEBUG][__init__] captura: dist_final={self.dist_final_creeper}m '
              f'avanco_final={self.avanco_final_creeper}m '
              f'vel_max_aprox={self.vel_max_aprox}m/s '
              f'max_tentativas={self.max_tentativas_creeper} '
              f'timeout_aproximar={self.tempo_max_aproximar}s')

        # ------------------------------------------------------------------
        # Publishers / subscribers
        # ------------------------------------------------------------------
        self.cmd_vel_pub = self.create_publisher(Twist, 'cmd_vel', 10)
        self.map_sub = self.create_subscription(
            OccupancyGrid, '/map', self.map_callback,
            QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE,
                       durability=DurabilityPolicy.TRANSIENT_LOCAL))
        self.scan_sub = self.create_subscription(
            LaserScan, '/scan', self.scan_callback,
            QoSProfile(depth=10, reliability=ReliabilityPolicy.BEST_EFFORT))
        self.image_sub = self.create_subscription(
            CompressedImage, '/camera/image_raw/compressed', self.image_callback,
            QoSProfile(depth=10, reliability=ReliabilityPolicy.BEST_EFFORT))
        self.tag_sub = self.create_subscription(
            TaginfoArray, '/tag_list', self.tag_callback, 10)
        print('[DEBUG][__init__] pub/sub criados. __init__ finalizado')

    # ------------------------------------------------------------------
    # Leitura de parâmetros
    # ------------------------------------------------------------------
    def _param_raw(self, name, default):
        if not self.has_parameter(name):
            self.declare_parameter(name, default)
        v = self.get_parameter(name).value
        return v if v is not None else default

    def _param_str(self, name, default=''):
        v = self._param_raw(name, default)
        if v is None:
            return ''
        return str(v).strip()

    def _param_bool(self, name, default):
        v = self._param_raw(name, default)
        if isinstance(v, bool):
            return v
        if v is None:
            return default
        return _parse_bool(v, default)

    def _param_float(self, name, default):
        v = self._param_raw(name, default)
        try:
            return float(v)
        except (TypeError, ValueError):
            return float(default)

    # ------------------------------------------------------------------
    # Utilidades
    # ------------------------------------------------------------------
    def agora(self):
        return self.get_clock().now().nanoseconds / 1e9

    def reset(self):
        print('[DEBUG][reset] resetando estado...')
        self.twist = Twist()
        self.robot_state = 'varrer_inicio'
        self.inicio_estado = self.agora()
        self.caminho = []
        self.alvo = None
        self.tipo_alvo_atual = None
        self.inicio_alvo = self.agora()
        self.ultimo_planejamento = 0.0
        self.proibidos = []
        self.recuos = 0
        self.falhas = 0
        self.partida = None
        self.yaw_partida = 0.0
        self.fim = None
        self.grade_pronta = False
        self.origem_grade = None
        self.yaw_grade = 0.0
        self.yaw_grade_mundo = 0.0
        self.lado_quadrado = 0.60
        self.inicio_calibracao_grade = None
        self.ultima_amostra_orientacao_grade = 0.0
        self.amostras_orientacao_grade = []
        self.quadrado_atual = (0, 0)
        self.quadrado_alvo = None
        self.quadrados_visitados = set()
        self.quadrados_visitados_geometria = []
        self.quadrados_pendentes = set()
        self.quadrados_origens = {}
        self._last_frontier_debug = 0.0
        self._last_neighbor_debug = 0.0
        self._last_grade_debug = 0.0
        self.angulo_varredura_inicial = 0.0
        self.yaw_varredura_inicial_anterior = None
        self._last_inicio_spin_log = 0.0
        self.ref_pos = None
        self.ref_tempo = self.agora()
        self.creeper = None
        self.creeper_alvo = None
        self.creeper_capturado = False
        self.creeper_falhou = False
        self.tentativas_creeper = 0
        self.tempo_inicio_aproximar = None
        self.creeper_visto_inicio = None
        self.creeper_visto_inicio_tempo = 0.0
        self.tag_secreta_lida = False
        self.tag_secreta_info = None
        self.tag_saida_atual = None
        self.tempo_ultimo_saida = None
        self.quinas_varridas = []
        self.quina_atual = None
        self.angulo_varredura = 0.0
        self.yaw_varredura_anterior = self.yaw
        self.tempo_ultimo_creeper = None
        self.fase_creeper = None
        self.pose_inicio_aprox = None
        self.dist_alvo_creeper = 0.0
        self.resultado = None
        self.ultimo_desenho = 0.0
        self._last_state = None
        self.inicio_exploracao = self.agora()
        self.buscar_saida_ativo = False
        self._garra_wait_inicio = None
        # Passo 4: limpa eventual fila pendente de garra do construtor
        self.limpar_garra()
        self.mapa.limpar_historico()
        self.mapa.penalidade_visita = 10.0
        if self.timer is None:
            self.timer = self.create_timer(self.periodo, self.control)
            print(f'[DEBUG][reset] timer criado (periodo={self.periodo}s)')
        if hasattr(self, '_raio_robo_original'):
            self.mapa.raio_robo = self._raio_robo_original   # NOVO
        print('[DEBUG][reset] reset concluído')

    # ------------------------------------------------------------------
    # Callbacks
    # ------------------------------------------------------------------
    def tag_callback(self, msg):
        self.tags_list = msg.tags if msg is not None else []
        self.avisos_tags.observar(self.tags_list)
        self.tags_tempo = self.agora()

    def map_callback(self, msg):
        contador_antes = self.mapa._grid_contador
        self.mapa.atualizar(msg)
        mudou = self.mapa._grid_contador != contador_antes
        if self.agora() - self._last_map_log > 5.0:
            area = self.mapa.get_area_estimada()
            area_str = (f'[{area[0]:.1f},{area[1]:.1f}]x[{area[2]:.1f},{area[3]:.1f}]'
                        if area else 'None')
            info = msg.info
            q = info.origin.orientation
            origem_yaw = np.arctan2(
                2.0 * (q.w * q.z + q.x * q.y),
                1.0 - 2.0 * (q.y * q.y + q.z * q.z))
            print(f'[DEBUG][map_callback] atualizou={mudou} '
                  f'entrada={info.width}x{info.height} res={info.resolution:.3f}m '
                  f'frame={msg.header.frame_id} '
                  f'origem=({info.origin.position.x:.2f},'
                  f'{info.origin.position.y:.2f},'
                  f'{np.degrees(origem_yaw):.1f}°) '
                  f'interno={self.mapa.largura}x{self.mapa.altura} '
                  f'livres={int(self.mapa.livre.sum())} '
                  f'incertos={int(self.mapa.incerto.sum())} '
                  f'ocupados={int(self.mapa.ocupado.sum())} '
                  f'desconhecidos={int(self.mapa.desconhecido.sum())} '
                  f'navegaveis={int(self.mapa.navegavel.sum())} '
                  f'frame_yaw={np.degrees(self.mapa.frame_yaw):.1f}° '
                  f'area_est={area_str}')
            self._last_map_log = self.agora()

    def scan_callback(self, msg):
        r = np.array(msg.ranges, dtype=float)
        a = msg.angle_min + np.arange(len(r)) * msg.angle_increment
        a = np.arctan2(np.sin(a), np.cos(a))
        r[~np.isfinite(r) | (r < max(msg.range_min, 0.05))] = np.inf
        self.scan_ranges = r
        self.scan_angulos = a
        if self.agora() - self._last_scan_log > 5.0:
            ok = np.isfinite(r)
            validos = r[ok]
            faixa = (f'min={validos.min():.2f}m med='
                     f'{np.median(validos):.2f}m max={validos.max():.2f}m'
                     if len(validos) else 'sem retornos válidos')
            print(f'[DEBUG][scan_callback] frame={msg.header.frame_id} '
                  f'pts={len(r)} válidos={int(ok.sum())} '
                  f'range=[{msg.range_min:.2f},{msg.range_max:.2f}]m '
                  f'angle_inc={msg.angle_increment:.4f}rad {faixa}')
            self._last_scan_log = self.agora()

    def menor_distancia(self, centro, abertura):
        if self.scan_ranges is None:
            return np.inf
        dif = np.arctan2(np.sin(self.scan_angulos - centro),
                         np.cos(self.scan_angulos - centro))
        setor = self.scan_ranges[np.abs(dif) <= abertura]
        return np.min(setor) if len(setor) > 0 else np.inf

    def distancia_livre_frente(self):
        if self.scan_ranges is None:
            return np.inf
        ok = np.isfinite(self.scan_ranges)
        px = self.scan_ranges[ok] * np.cos(self.scan_angulos[ok])
        py = self.scan_ranges[ok] * np.sin(self.scan_angulos[ok])
        na_frente = px[(px > 0) & (np.abs(py) < self.meia_largura)]
        return np.min(na_frente) if len(na_frente) > 0 else np.inf

    def _tag_posicao_mapa(self, tag):
        if self.w is None or self.w <= 0 or not self.pose_ok:
            return None
        cx = float(tag.center.x)
        angulo = ((self.w - cx) / self.w) * np.radians(self.fov_camera / 2)
        distancia = float(tag.distance)
        return (self.x + distancia * np.cos(self.yaw + angulo),
                self.y + distancia * np.sin(self.yaw + angulo))

    def _registrar_tag_secreta(self, tag, distancia):
        pos = self._tag_posicao_mapa(tag)
        info = self.tag_secreta_info
        primeira = info is None
        melhor = (not primeira and pos is not None and
                  (info['x_map'] is None or distancia < info['distancia']))
        if not (primeira or melhor):
            return
        self.tag_secreta_info = {
            'id': normalizar_id(tag.id),
            'distancia': distancia,
            'x_map': pos[0] if pos else None,
            'y_map': pos[1] if pos else None,
            'x_robo': self.x if self.pose_ok else None,
            'y_robo': self.y if self.pose_ok else None,
            'leituras': (info['leituras'] + 1) if info else 1,
        }
        self.tag_secreta_lida = True
        if primeira:
            if pos:
                print(f'[EXPLORAR] TAG SECRETA lida: id={tag.id}, '
                      f'posição estimada=({pos[0]:.2f}, {pos[1]:.2f}) '
                      f'a {distancia:.2f}m')
            else:
                print(f'[EXPLORAR] TAG SECRETA lida: id={tag.id}, '
                      f'distância={distancia:.2f}m (pose indisponível)')

    def posicao_tag_secreta_texto(self):
        info = self.tag_secreta_info
        if info is None:
            return 'Tag secreta não encontrada'
        if info['x_map'] is None:
            return (f'Tag secreta {info["id"]} encontrada, mas sem posição no '
                    f'mapa (vista a {info["distancia"]:.2f}m)')
        return (f'Tag secreta {info["id"]} na posição '
                f'x={info["x_map"]:.2f} m, y={info["y_map"]:.2f} m '
                f'(melhor leitura a {info["distancia"]:.2f}m)')

    def _registrar_falha_creeper(self, motivo):
        self.tentativas_creeper += 1
        print(f'[EXPLORAR] AVISO: falha em pegar creeper ({motivo}) — '
              f'tentativa {self.tentativas_creeper}/{self.max_tentativas_creeper}')
        if self.tentativas_creeper >= self.max_tentativas_creeper:
            if not self.creeper_falhou:
                print('[EXPLORAR] AVISO: creeper não capturado após '
                      f'{self.tentativas_creeper} tentativas. Prosseguindo.')
            self.creeper_falhou = True
        self.creeper_alvo = None
        self.creeper = None
        self.fase_creeper = None
        self.tempo_inicio_aproximar = None
        self.pose_inicio_aprox = None
        self._garra_wait_inicio = None
        self.limpar_garra()
        self.robot_state = self._proximo_planejamento()

    # ------------------------------------------------------------------
    # Imagem / detecção
    # ------------------------------------------------------------------
    def image_callback(self, msg):
        if len(msg.data) == 0:
            return
        try:
            bgr = self.bridge.compressed_imgmsg_to_cv2(msg, 'bgr8')
        except Exception:
            return
        if bgr is None:
            return

        self.w = bgr.shape[1] / 2
        agora = self.agora()
        creepers, centros = self.detector.detectar(bgr, self.tags_list)
        registro_vistos.registrar_creepers(creepers)

        estados_busca = ('varrer_inicio', 'girar', 'planejar', 'seguir', 'recuar')
        if (self.id_alvo is not None and self.cor_alvo is not None and
                self.robot_state in estados_busca and self.creeper_alvo is None and
                not self.creeper_capturado and not self.creeper_falhou):
            for c in creepers:
                if (normalizar_id(c['id']) == self.id_alvo and
                        c['color'] == self.cor_alvo and
                        0.10 < c['distancia'] <= self.dist_ativar_creeper):
                    angulo = ((self.w - c['tag_x']) / self.w
                              * np.radians(self.fov_camera / 2))
                    c['angulo'] = angulo
                    c['x_map'] = self.x + c['distancia'] * np.cos(self.yaw + angulo)
                    c['y_map'] = self.y + c['distancia'] * np.sin(self.yaw + angulo)
                    if self.robot_state == 'varrer_inicio':
                        self.creeper_visto_inicio = c
                        self.creeper_visto_inicio_tempo = agora
                    else:
                        self.creeper_alvo = c
                        self.creeper = c
                        self.tempo_ultimo_creeper = agora
                        self.fase_creeper = 'alinhar'
                        print(f'[EXPLORAR] ALVO DETECTADO id={c["id"]} '
                              f'cor={c["color"]} dist={c["distancia"]:.2f}m '
                              f'-> pegar_creeper')
                        self.robot_state = 'pegar_creeper'
                    break

        if self.robot_state == 'pegar_creeper' and self.creeper_alvo is not None:
            for c in creepers:
                if (normalizar_id(c['id']) == self.id_alvo and
                        c['color'] == self.cor_alvo):
                    angulo = ((self.w - c['tag_x']) / self.w
                              * np.radians(self.fov_camera / 2))
                    c['angulo'] = angulo
                    c['x_map'] = self.x + c['distancia'] * np.cos(self.yaw + angulo)
                    c['y_map'] = self.y + c['distancia'] * np.sin(self.yaw + angulo)
                    self.creeper_alvo = c
                    self.tempo_ultimo_creeper = agora
                    break

        tag_saida_vista_agora = False
        for tag in self.tags_list:
            tag_id = normalizar_id(tag.id)
            distancia = float(tag.distance)
            if distancia <= 0:
                continue
            if tag_id == self.id_tag_secreta:
                self._registrar_tag_secreta(tag, distancia)
            if tag_id == self.id_tag_saida:
                self.tag_saida_atual = (distancia, int(tag.center.x))
                self.tempo_ultimo_saida = agora
                tag_saida_vista_agora = True

        # ------------------------------------------------------------------
        # Passo 5: aceita leitura da tag de saída mesmo se ela já saiu do
        # frame (janela de 2 s), evitando perder a detecção entre frames.
        # ------------------------------------------------------------------
        saida_vista_recente = (
            self.tag_saida_atual is not None and
            self.tempo_ultimo_saida is not None and
            agora - self.tempo_ultimo_saida < 2.0
        )
        saida_detectada = tag_saida_vista_agora or saida_vista_recente

        pre_requisitos_ok = self.creeper_capturado and self.tag_secreta_lida
        if (pre_requisitos_ok and saida_detectada and
                self.robot_state not in ('stop', 'done')):
            print(f'[EXPLORAR] Tag de saída {self.id_tag_saida} detectada '
                  f'(dist={self.tag_saida_atual[0]:.2f}m). '
                  'Ativando segue-linha.')
            self.resultado = 'saida'
            self.robot_state = 'stop'
        elif (pre_requisitos_ok and self.robot_state not in
              ('ir_para_objetivo', 'varrer_saida', 'buscar_saida',
               'stop', 'done')):
            print('[EXPLORAR] Creeper e tag secreta confirmados; indo ao '
                  'objetivo do labirinto para procurar a saída.')
            self.caminho = []
            self.ultimo_planejamento = 0.0
            self.fim = None
            self.robot_state = 'ir_para_objetivo'
        elif (self.creeper_falhou and self.tag_secreta_lida and
              not self.creeper_capturado and
              self.robot_state in ('planejar', 'seguir', 'recuar')):
            if not self.buscar_saida_ativo:
                print('[EXPLORAR] AVISO: creeper não capturado; tag secreta '
                      'lida. Ativando busca pela saída mesmo assim.')
                self.iniciar_busca_saida()

        if self.mostrar:
            vis = self.detector.desenhar(bgr, centros, creepers, self.tags_list)
            status = (f"estado={self.robot_state} alvo={self.id_alvo}/"
                      f"{self.cor_alvo} capturado={self.creeper_capturado} "
                      f"falhou={self.creeper_falhou}")
            cv2.putText(vis, status, (10, 25), cv2.FONT_HERSHEY_SIMPLEX,
                        0.55, (255, 255, 255), 2)
            if self.creeper_alvo is not None:
                c = self.creeper_alvo
                cv2.putText(vis, f"ALVO d={c['distancia']:.2f}m",
                            (10, 50), cv2.FONT_HERSHEY_SIMPLEX,
                            0.6, (255, 255, 0), 2)
            cv2.putText(vis, f"secreta={self.tag_secreta_lida} saida={self.id_tag_saida} "
                             f"quinas_varridas={len(self.quinas_varridas)}",
                        (10, 75), cv2.FONT_HERSHEY_SIMPLEX,
                        0.55, (255, 255, 255), 2)
            self.avisos_tags.desenhar(vis)
            cv2.imshow(self.janela_creeper, vis)
            registro_vistos.desenhar()
            cv2.waitKey(1)

        if (self.creeper_alvo is None and agora - self._ultimo_log_deteccao >= 3.0):
            ids = [normalizar_id(t.id) for t in self.tags_list]
            contagens = {cor: len(lista) for cor, lista in centros.items()}
            associados = [f'{c["id"]}:{c["color"]}' for c in creepers]
            print(f'[DETECTOR] tag_alvo={self.id_alvo} cor={self.cor_alvo} '
                  f'tags={ids} manchas={contagens} associados={associados}')
            self._ultimo_log_deteccao = agora

    # ------------------------------------------------------------------
    # Planejamento
    # ------------------------------------------------------------------
    def proibir_alvo(self):
        if self.alvo is not None:
            self.proibidos.append(self.alvo)
        self.alvo = None
        self.caminho = []
        self.recuos = 0
        self.tipo_alvo_atual = None

    def _mascara_area_rota(self):
        """Células permitidas pela região de exploração.

        Passo 2: quando `usar_area_rota=False`, devolve máscara totalmente
        livre para não bloquear exploração em labs não calibrados.
        """
        if not self.usar_area_rota or self.partida is None:
            if self.mapa.pronto:
                return np.ones_like(self.mapa.navegavel, dtype=bool)
            return None
        self.mapa._mascara_params = (
            self.partida, self.yaw_partida, self.margem_atras,
            self.limite_esquerda, self.frente_proibida, None, 0.0)
        return self.mapa.mascara_area_exploracao(
            self.partida, self.yaw_partida,
            margem_atras=self.margem_atras,
            limite_esquerda=self.limite_esquerda,
            frente_proibida=self.frente_proibida)

    def _proximo_planejamento(self):
        return 'buscar_saida' if self.buscar_saida_ativo else 'planejar'

    def calcular_plano(self, manter_alvo=False, dijkstra_pronto=False):
        if not self.pose_ok or not self.mapa.pronto:
            return False

        if (self.tempo_maximo_exploracao is not None and
                self.agora() - self.inicio_exploracao > self.tempo_maximo_exploracao):
            return False

        self.ultimo_planejamento = self.agora()
        i, j = self.mapa.mundo_para_celula(self.x, self.y)
        inicio = self.mapa.celula_navegavel_proxima(i, j, raio=0.5)
        if inicio is None:
            return False
        if not dijkstra_pronto:
            if not self.mapa.dijkstra(inicio, self._mascara_area_rota()):
                return False

        celula = None
        caminho = None

        if manter_alvo and self.alvo is not None:
            ai, aj = self.mapa.mundo_para_celula(*self.alvo)
            if self.mapa.dentro(ai, aj) and np.isfinite(self.mapa.dist[ai, aj]):
                janela = self.mapa.nao_explorado_significativo[
                    max(0, ai - 3):ai + 4, max(0, aj - 3):aj + 4]
                if janela.any():
                    celula = (ai, aj)
                    try:
                        caminho = self.mapa.caminho_ate(celula)
                    except Exception:
                        caminho = None
                    if caminho is None:
                        self.alvo = None
                        celula = None

        if celula is None:
            for dist_max in (2.0, 4.0, None):
                c = self.mapa.escolher_alvo_cobertura(
                    self.proibidos, self.raio_proibido, self.partida,
                    self.raio_maximo, dist_maxima_caminho=dist_max,
                    pos_robo=(self.x, self.y), yaw_robo=self.yaw,
                    partida=self.partida, yaw_partida=self.yaw_partida,
                    margem_atras=self.margem_atras,
                    limite_esquerda=self.limite_esquerda,
                    frente_proibida=self.frente_proibida,
                    fim=self.fim, raio_fim=self.raio_fim_permitido)
                if c is None:
                    break
                try:
                    caminho = self.mapa.caminho_ate(c)
                except Exception:
                    caminho = None
                if caminho is not None:
                    celula = c
                    self.tipo_alvo_atual = 'cobertura'
                    print(f'[DEBUG][calcular_plano] COBERTURA (lim={dist_max}m) '
                          f'em {self.mapa.celula_para_mundo(*c)}')
                    break
                xc, yc = self.mapa.celula_para_mundo(*c)
                self.proibidos.append((xc, yc))
                if len(self.proibidos) > 100:
                    self.proibidos = self.proibidos[-50:]

        if celula is None:
            for dist_max in (1.5, 3.0, 5.0, None):
                for _ in range(3):
                    c = self.mapa.escolher_fronteira(
                        self.proibidos, self.raio_proibido, self.partida,
                        self.raio_maximo, semiplano=None,
                        dist_maxima_caminho=dist_max,
                        pos_robo=(self.x, self.y), yaw_robo=self.yaw,
                        partida=self.partida, yaw_partida=self.yaw_partida,
                        margem_atras=self.margem_atras,
                        limite_esquerda=self.limite_esquerda,
                        frente_proibida=self.frente_proibida,
                        fim=self.fim, raio_fim=self.raio_fim_permitido)
                    if c is None:
                        break
                    try:
                        caminho = self.mapa.caminho_ate(c)
                    except Exception:
                        caminho = None
                    if caminho is not None:
                        celula = c
                        self.tipo_alvo_atual = 'fronteira'
                        print(f'[DEBUG][calcular_plano] FRONTEIRA (lim={dist_max}m)')
                        break
                    xc, yc = self.mapa.celula_para_mundo(*c)
                    self.proibidos.append((xc, yc))
                    if len(self.proibidos) > 100:
                        self.proibidos = self.proibidos[-50:]
                if celula is not None:
                    break

        if celula is None:
            self.caminho = []
            return False

        novo_alvo = self.mapa.celula_para_mundo(*celula)
        if self.alvo is None or np.hypot(novo_alvo[0] - self.alvo[0],
                                         novo_alvo[1] - self.alvo[1]) > 0.1:
            self.inicio_alvo = self.agora()
            self.recuos = 0
            self.alvo = novo_alvo

        self.caminho = caminho
        self.desenhar_mapa(forcar=True)
        return True

    # ------------------------------------------------------------------
    # Desenho
    # ------------------------------------------------------------------
    def desenhar_mapa(self, forcar=False):
        if not self.mostrar or not self.mapa.pronto:
            return
        if not forcar and self.agora() - self.ultimo_desenho < 0.5:
            return
        self.mapa.proibidos_vis = self.proibidos
        if not self.mostrar_area_cortada:
            self.mapa._mascara_params = None

        quadrados_vis = []
        if self.grade_pronta:
            for avancado, lateral, lado in self.quadrados_visitados_geometria:
                mx, my = self._ponto_grade_mapa(avancado, lateral)
                x, y = self.mapa.mapa_local_para_mundo(mx, my)
                quadrados_vis.append((x, y, lado,
                                      self.yaw_grade_mundo, 'visitado'))
            for indice in self.quadrados_pendentes:
                x, y = self._centro_quadrado(indice)
                quadrados_vis.append((x, y, self.lado_quadrado,
                                      self.yaw_grade_mundo, 'pendente'))

        self.ultimo_desenho = self.agora()
        cv2.imshow('Mapa - Explorar',
                   self.mapa.desenhar(self.x, self.y, self.caminho,
                                      self.alvo, self.fim,
                                      quadrados_vis=quadrados_vis))
        cv2.waitKey(1)

    # ------------------------------------------------------------------
    # Grade de quadrantes
    # ------------------------------------------------------------------
    def _registrar_quadrado_visitado(self, indice):
        indice = (int(indice[0]), int(indice[1]))
        self.quadrados_visitados.add(indice)
        self.quadrados_pendentes.discard(indice)
        self.quadrados_origens.pop(indice, None)
        centro_avancado = indice[0] * self.lado_quadrado
        centro_lateral = indice[1] * self.lado_quadrado
        registro = (centro_avancado, centro_lateral, self.lado_quadrado)
        if not any(abs(registro[0] - existente[0]) < 0.02 and
                   abs(registro[1] - existente[1]) < 0.02 and
                   abs(registro[2] - existente[2]) < 0.02
                   for existente in self.quadrados_visitados_geometria):
            self.quadrados_visitados_geometria.append(registro)

    def _mascara_quadrantes_visitados(self):
        mascara = np.zeros(self.mapa.grid.shape, dtype=np.uint8)
        c = np.cos(self.yaw_grade_mundo)
        s = np.sin(self.yaw_grade_mundo)
        for avancado, lateral, lado in self.quadrados_visitados_geometria:
            mx, my = self._ponto_grade_mapa(avancado, lateral)
            cx, cy = self.mapa.mapa_local_para_mundo(mx, my)
            meia = lado / 2.0
            vertices = []
            for f, l in ((-meia, -meia), (-meia, meia),
                         (meia, meia), (meia, -meia)):
                x = cx + f * c - l * s
                y = cy + f * s + l * c
                i, j = self.mapa.mundo_para_celula(x, y)
                vertices.append((j, i))
            poligono = np.asarray(vertices, dtype=np.int32).reshape((-1, 1, 2))
            cv2.fillPoly(mascara, [poligono], 1)
        return mascara.astype(bool)

    def _centro_quadrado_mapa(self, indice):
        i, j = indice
        return self._ponto_grade_mapa(
            i * self.lado_quadrado, j * self.lado_quadrado)

    def _ponto_grade_mapa(self, avancado, lateral):
        c = np.cos(self.yaw_grade)
        s = np.sin(self.yaw_grade)
        return (self.origem_grade[0] + avancado * c - lateral * s,
                self.origem_grade[1] + avancado * s + lateral * c)

    def _centro_quadrado(self, indice):
        return self.mapa.mapa_local_para_mundo(
            *self._centro_quadrado_mapa(indice))

    def _estimar_orientacao_paredes_iniciais(self, raio_m=3.0):
        if not self.mapa.pronto or self.mapa.res <= 0:
            return None
        cx_pos, cy_pos = (self.partida if self.partida is not None
                          else (self.x, self.y))
        centro_i, centro_j = self.mapa.mundo_para_celula(cx_pos, cy_pos)
        raio_px = max(1, int(np.ceil(raio_m / self.mapa.res)))
        i0, i1 = max(0, centro_i - raio_px), min(
            self.mapa.altura, centro_i + raio_px + 1)
        j0, j1 = max(0, centro_j - raio_px), min(
            self.mapa.largura, centro_j + raio_px + 1)
        paredes = self.mapa.ocupado[i0:i1, j0:j1].astype(np.uint8) * 255
        if paredes.size == 0 or int(np.count_nonzero(paredes)) < 12:
            return None
        bordas = cv2.Canny(paredes, 50, 150, apertureSize=3)
        minimo_px = max(6, int(np.ceil(0.35 / self.mapa.res)))
        linhas = cv2.HoughLinesP(
            bordas, 1, np.pi / 720.0,
            threshold=max(6, minimo_px // 2),
            minLineLength=minimo_px,
            maxLineGap=max(2, int(np.ceil(0.15 / self.mapa.res)))
        )
        if linhas is None:
            return None
        angulos = []
        pesos = []
        for linha in np.asarray(linhas).reshape(-1, 4):
            x1, y1, x2, y2 = map(float, linha)
            dx, dy = x2 - x1, y2 - y1
            comprimento = np.hypot(dx, dy) * self.mapa.res
            if comprimento < 0.35:
                continue
            angulos.append(self.mapa.origem_yaw + np.arctan2(dy, dx))
            pesos.append(comprimento)
        if len(angulos) < 2 or sum(pesos) < 0.9:
            return None
        angulos = np.asarray(angulos, dtype=float)
        pesos = np.asarray(pesos, dtype=float)
        c = float(np.sum(pesos * np.cos(4.0 * angulos)))
        s = float(np.sum(pesos * np.sin(4.0 * angulos)))
        direcao = 0.25 * np.arctan2(s, c)
        erro = 0.25 * np.abs(np.arctan2(
            np.sin(4.0 * (angulos - direcao)),
            np.cos(4.0 * (angulos - direcao))))
        inliers = erro <= np.radians(5.0)
        if int(inliers.sum()) < 2:
            return None
        c = float(np.sum(pesos[inliers] * np.cos(4.0 * angulos[inliers])))
        s = float(np.sum(pesos[inliers] * np.sin(4.0 * angulos[inliers])))
        confianca = np.hypot(c, s) / float(pesos[inliers].sum())
        comprimento = float(pesos[inliers].sum())
        if confianca < 0.75 or comprimento < 0.9:
            return None
        direcao = 0.25 * np.arctan2(s, c)
        return float(direcao), float(confianca), comprimento

    def _amostrar_orientacao_paredes(self):
        agora = self.agora()
        if agora - self.ultima_amostra_orientacao_grade < 0.20:
            return
        self.ultima_amostra_orientacao_grade = agora
        estimativa = self._estimar_orientacao_paredes_iniciais()
        if estimativa is None:
            return
        angulo, concentracao, comprimento = estimativa
        if concentracao < 0.55 or comprimento < 1.0:
            return
        self.amostras_orientacao_grade.append(
            (float(angulo), float(concentracao), float(comprimento)))
        self.amostras_orientacao_grade = self.amostras_orientacao_grade[-8:]

    def _orientacao_paredes_calibrada(self):
        if not self.amostras_orientacao_grade:
            return None
        dados = np.asarray(self.amostras_orientacao_grade, dtype=float)
        angulos, concentracoes, comprimentos = dados.T
        pesos = np.maximum(0.1, concentracoes * comprimentos)

        def media_ponderada(selecao):
            w = pesos[selecao]
            a = angulos[selecao]
            c = float(np.sum(w * np.cos(4.0 * a)))
            s = float(np.sum(w * np.sin(4.0 * a)))
            direcao = 0.25 * np.arctan2(s, c)
            confianca = np.hypot(c, s) / max(float(w.sum()), 1e-9)
            return direcao, confianca

        direcao, _ = media_ponderada(np.ones(len(dados), dtype=bool))
        erro = 0.25 * np.abs(np.arctan2(
            np.sin(4.0 * (angulos - direcao)),
            np.cos(4.0 * (angulos - direcao))))
        inliers = erro <= np.radians(4.0)
        if not inliers.any():
            return None
        direcao, confianca = media_ponderada(inliers)
        if confianca < 0.70:
            return None
        comprimento = float(comprimentos[inliers].sum())
        return float(direcao), float(confianca), comprimento

    def _inicializar_grade_quadrada(self):
        if not self.pose_ok or not self.mapa.pronto:
            if self.agora() - self._last_grade_debug > 3.0:
                print(f'[DEBUG][grade_init] pose_ok={self.pose_ok} '
                      f'mapa_pronto={self.mapa.pronto}; aguardando dados.')
                self._last_grade_debug = self.agora()
            return False
        agora = self.agora()
        if self.inicio_calibracao_grade is None:
            self.inicio_calibracao_grade = agora
            self.amostras_orientacao_grade = []
            self.ultima_amostra_orientacao_grade = 0.0
            print('[DEBUG][grade_calibracao] aguardando o mapa acumular '
                  'leituras de parede por 1.0s.')
        self._amostrar_orientacao_paredes()
        tempo_calibrando = agora - self.inicio_calibracao_grade
        if tempo_calibrando < 1.0:
            return False
        orientacao = self._orientacao_paredes_calibrada()
        eixo_paredes = (orientacao[0] if orientacao is not None
                        else self.mapa.frame_yaw)
        self.yaw_grade_mundo = eixo_paredes + round(
            (self.yaw - eixo_paredes) / (np.pi / 2.0)) * (np.pi / 2.0)
        self.yaw_grade = np.arctan2(
            np.sin(self.yaw_grade_mundo - self.mapa.frame_yaw),
            np.cos(self.yaw_grade_mundo - self.mapa.frame_yaw))
        self.lado_quadrado = 0.60
        if self.partida is None:
            self.partida = (self.x, self.y)
        self.yaw_partida = self.yaw_grade_mundo
        mapa_x, mapa_y = self.mapa.mundo_para_mapa_local(*self.partida)
        self.origem_grade = (mapa_x, mapa_y)
        print(f'[DEBUG][grade_init] partida=({self.partida[0]:.2f},'
              f'{self.partida[1]:.2f}) '
              f'yaw_grade_mundo={np.degrees(self.yaw_grade_mundo):.1f}° '
              f'calibracao={"paredes" if orientacao else "frame_yaw"}')
        self.quadrado_atual = (0, 0)
        self.quadrado_alvo = None
        self.quadrados_visitados = set()
        self.quadrados_visitados_geometria = []
        self.quadrados_pendentes = set()
        self.quadrados_origens = {}
        self._registrar_quadrado_visitado((0, 0))
        self.grade_pronta = True
        print(f'[EXPLORAR] Grade fixa: quadrantes de '
              f'{self.lado_quadrado:.2f}m, '
              f'eixo={np.degrees(self.yaw_grade):.1f}° '
              f'(referência={"paredes iniciais" if orientacao else "mapa"}).')
        return True

    def _registrar_aberturas_quadrados(self):
        i, j = self.quadrado_atual
        novas = 0
        estados = []
        for di, dj in ((1, 0), (0, -1), (0, 1), (-1, 0)):
            vizinho = (i + di, j + dj)
            if vizinho in self.quadrados_visitados:
                estados.append(f'{vizinho}=visitado')
                continue
            centro = self._centro_quadrado_mapa(vizinho)
            centro_mundo = self.mapa.mapa_local_para_mundo(*centro)
            ci, cj = self.mapa.mundo_para_celula(*centro_mundo)
            if self.mapa.dentro(ci, cj):
                novo = vizinho not in self.quadrados_pendentes
                self.quadrados_pendentes.add(vizinho)
                self.quadrados_origens.setdefault(vizinho, set()).add(
                    self.quadrado_atual)
                novas += int(novo)
                estados.append(f'{vizinho}=dentro_mapa')
            else:
                estados.append(f'{vizinho}=fora_mapa')
        if self.agora() - self._last_neighbor_debug > 2.0:
            print(f'[DEBUG][quadrantes_criados] atual={self.quadrado_atual} '
                  f'novos={novas} pendentes={len(self.quadrados_pendentes)} '
                  f'direcoes={", ".join(estados)}')
            self._last_neighbor_debug = self.agora()

    def _centro_quadrante_permitido(self, indice, mascara_rota):
        centro_mapa = self._centro_quadrado_mapa(indice)
        centro_mundo = self.mapa.mapa_local_para_mundo(*centro_mapa)
        ci, cj = self.mapa.mundo_para_celula(*centro_mundo)
        if (not self.mapa.dentro(ci, cj) or not mascara_rota[ci, cj]):
            return None
        return centro_mundo

    def _celula_quadrante_planejavel(self, indice, mascara_rota,
                                      exigir_rota=True):
        centro_mundo = self._centro_quadrante_permitido(indice, mascara_rota)
        if centro_mundo is None:
            return None
        ci, cj = self.mapa.mundo_para_celula(*centro_mundo)
        celula = self.mapa.celula_navegavel_proxima(
            ci, cj, raio=max(0.15, self.lado_quadrado * 0.25))
        if celula is None:
            return None
        ai, aj = celula
        if not mascara_rota[ai, aj]:
            return None
        if exigir_rota and not np.isfinite(self.mapa.dist[ai, aj]):
            return None
        pos = self.mapa.celula_para_mundo(ai, aj)
        erro_centro = np.hypot(pos[0] - centro_mundo[0],
                               pos[1] - centro_mundo[1])
        if erro_centro > self.lado_quadrado * 0.30:
            return None
        return celula

    def _planejar_quadrado(self):
        if not self.grade_pronta and not self._inicializar_grade_quadrada():
            return False

        if self.alvo is not None and self.quadrado_alvo is not None:
            if np.hypot(self.x - self.alvo[0], self.y - self.alvo[1]) < \
                    max(self.tolerancia_alvo, self.lado_quadrado * 0.20):
                self.quadrado_atual = self.quadrado_alvo
                self._registrar_quadrado_visitado(self.quadrado_atual)
                self.quadrados_pendentes.discard(self.quadrado_atual)
                self.alvo = None
                self.caminho = []
                self.quadrado_alvo = None
                self.tipo_alvo_atual = None

        self._registrar_aberturas_quadrados()
        i, j = self.mapa.mundo_para_celula(self.x, self.y)
        inicio = self.mapa.celula_navegavel_proxima(i, j, raio=0.5)
        mascara_rota = self._mascara_area_rota()
        mascara_visitados = self._mascara_quadrantes_visitados()
        self.desenhar_mapa()
        if inicio is None:
            return False

        dijkstra_ok = self.mapa.dijkstra(
            inicio, mascara_rota, mascara_visitados,
            self.penalidade_quadrante_explorado)
        if not dijkstra_ok:
            return False

        candidatos_adjacentes = []
        fronteiras = []
        diagnostico = {
            'pendentes': len(self.quadrados_pendentes),
            'ja_visitados': 0,
            'fora_mapa': 0,
            'corte_vermelho': 0,
            'sem_celula_livre': 0,
            'celula_no_corte': 0,
            'centro_desalinhado': 0,
            'fronteiras_livres': 0,
            'nao_adjacentes': 0,
            'rota_inacessivel': 0,
        }
        for indice in self.quadrados_pendentes:
            if indice in self.quadrados_visitados:
                diagnostico['ja_visitados'] += 1
                continue
            centro_mapa = self._centro_quadrado_mapa(indice)
            centro_mundo = self.mapa.mapa_local_para_mundo(*centro_mapa)
            ci, cj = self.mapa.mundo_para_celula(*centro_mundo)
            if not self.mapa.dentro(ci, cj):
                diagnostico['fora_mapa'] += 1
                continue
            if not mascara_rota[ci, cj]:
                diagnostico['corte_vermelho'] += 1
                continue
            celula = self.mapa.celula_navegavel_proxima(
                ci, cj, raio=max(0.15, self.lado_quadrado * 0.25))
            if celula is None:
                diagnostico['sem_celula_livre'] += 1
                continue
            ai, aj = celula
            if not mascara_rota[ai, aj]:
                diagnostico['celula_no_corte'] += 1
                continue
            pos = self.mapa.celula_para_mundo(ai, aj)
            erro_centro = np.hypot(pos[0] - centro_mundo[0],
                                   pos[1] - centro_mundo[1])
            if erro_centro > self.lado_quadrado * 0.30:
                diagnostico['centro_desalinhado'] += 1
                continue
            fronteiras.append(indice)
            diagnostico['fronteiras_livres'] += 1
            saltos = (abs(indice[0] - self.quadrado_atual[0]) +
                      abs(indice[1] - self.quadrado_atual[1]))
            if saltos != 1:
                diagnostico['nao_adjacentes'] += 1
                continue
            if not np.isfinite(self.mapa.dist[ai, aj]):
                diagnostico['rota_inacessivel'] += 1
                continue
            candidatos_adjacentes.append((self.mapa.dist[ai, aj], indice,
                                          celula))

        if self.agora() - self._last_frontier_debug > 2.0:
            resumo = ' '.join(f'{chave}={valor}'
                              for chave, valor in diagnostico.items())
            print(f'[DEBUG][fronteiras] atual={self.quadrado_atual} '
                  f'pose=({self.x:.2f},{self.y:.2f}) '
                  f'yaw={np.degrees(self.yaw):.1f}° '
                  f'malha={np.degrees(self.yaw_grade_mundo):.1f}° '
                  f'adjacentes_alcancaveis={len(candidatos_adjacentes)} '
                  f'{resumo}')
            self._last_frontier_debug = self.agora()

        tipo_alvo = 'quadrado'
        if candidatos_adjacentes:
            _, indice, celula = min(candidatos_adjacentes,
                                    key=lambda item: item[0])
        else:
            retornos = []
            for fronteira in fronteiras:
                for origem in self.quadrados_origens.get(fronteira, set()):
                    if (origem == self.quadrado_atual or
                            origem not in self.quadrados_visitados):
                        continue
                    celula_origem = self._celula_quadrante_planejavel(
                        origem, mascara_rota)
                    if celula_origem is None:
                        continue
                    oi, oj = celula_origem
                    distancia_grade = (
                        abs(origem[0] - self.quadrado_atual[0]) +
                        abs(origem[1] - self.quadrado_atual[1]))
                    penalidade_retorno = (self.penalidade_retorno_quadrante *
                                          max(1, distancia_grade))
                    score = self.mapa.dist[oi, oj] + penalidade_retorno
                    retornos.append((score, origem, celula_origem, fronteira))
            if retornos:
                _, indice, celula, fronteira = min(
                    retornos, key=lambda item: item[0])
                tipo_alvo = 'retorno_quadrante'
                print(f'[EXPLORAR] Sem vizinho livre em '
                      f'{self.quadrado_atual}; retornando ao quadrante '
                      f'{indice} para acessar {fronteira}.')
            else:
                self.twist = Twist()
                return False

        if celula is None:
            self.twist = Twist()
            return False
        caminho = self.mapa.caminho_ate(celula)
        if caminho is None:
            if tipo_alvo == 'quadrado':
                self.quadrados_pendentes.discard(indice)
                self.quadrados_origens.pop(indice, None)
            return False
        self.quadrado_alvo = indice
        self.alvo = self.mapa.celula_para_mundo(*celula)
        self.caminho = caminho
        self.tipo_alvo_atual = tipo_alvo
        self.inicio_alvo = self.agora()
        self.recuos = 0
        return True

    # ------------------------------------------------------------------
    # Passo 3: alvo dinâmico (substitui FIM heurístico)
    # ------------------------------------------------------------------
    def _escolher_fim_dinamico(self):
        """Escolhe dinamicamente o próximo alvo exploratório.

        Ordem: expansão de quadrantes -> cobertura/fronteira. Retorna
        None se nada encontrado (varredura + buscar_saida como fallback).
        """
        if not self.pose_ok or not self.mapa.pronto:
            return None
        if self._planejar_quadrado() and self.alvo is not None:
            return self.alvo
        if self.calcular_plano() and self.alvo is not None:
            return self.alvo
        return None

    # ------------------------------------------------------------------
    # Estados da máquina
    # ------------------------------------------------------------------
    def girar(self):
        self.twist = Twist()
        if not self.pose_ok or not self.mapa.pronto:
            self.get_logger().warn('Esperando /map e /amcl_pose...',
                                   throttle_duration_sec=2.0)
            self.inicio_estado = self.agora()
            return
        if not self.grade_pronta and not self._inicializar_grade_quadrada():
            return
        if (self.creeper_visto_inicio is not None and
                not self.creeper_capturado and not self.creeper_falhou and
                self.agora() - self.creeper_visto_inicio_tempo < 3.0 and
                self.creeper_visto_inicio.get('distancia', 999) < 3.0):
            print('[EXPLORAR] Creeper visto na varredura inicial; '
                  'priorizando captura antes da exploração.')
            self.creeper_alvo = self.creeper_visto_inicio
            self.creeper = self.creeper_visto_inicio
            self.tempo_ultimo_creeper = self.agora()
            self.fase_creeper = 'alinhar'
            self.robot_state = 'pegar_creeper'
            return
        self.robot_state = 'planejar'

    def varrer_inicio(self):
        self.twist = Twist()
        agora = self.agora()
        if not self.pose_ok or self.scan_ranges is None:
            if agora - self._last_inicio_spin_log > 2.0:
                print('[EXPLORAR] Aguardando pose e primeiro scan antes da '
                      'varredura inicial; robô parado.')
                self._last_inicio_spin_log = agora
            return
        if self.yaw_varredura_inicial_anterior is None:
            self.yaw_varredura_inicial_anterior = self.yaw
            self.inicio_estado = agora
            self.angulo_varredura_inicial = 0.0
            print('[EXPLORAR] Varredura inicial 360° para atualizar o mapa '
                  f'(vel={self.vel_giro_inicial:.2f}rad/s).')
            return
        delta_yaw = np.arctan2(
            np.sin(self.yaw - self.yaw_varredura_inicial_anterior),
            np.cos(self.yaw - self.yaw_varredura_inicial_anterior))
        self.angulo_varredura_inicial += max(0.0, float(delta_yaw))
        self.yaw_varredura_inicial_anterior = self.yaw
        alvo = 2.0 * np.pi * max(0.1, self.voltas_iniciais)
        if self.angulo_varredura_inicial >= alvo:
            print('[EXPLORAR] Varredura inicial concluída; calibrando grade '
                  f'(ângulo={np.degrees(self.angulo_varredura_inicial):.0f}°).')
            self.yaw_varredura_inicial_anterior = None
            self.robot_state = 'girar'
            return
        if agora - self.inicio_estado >= self.tempo_maximo_giro_inicial:
            print('[EXPLORAR] Limite da varredura inicial atingido '
                  f'({np.degrees(self.angulo_varredura_inicial):.0f}°); '
                  'seguindo para calibração do mapa.')
            self.yaw_varredura_inicial_anterior = None
            self.robot_state = 'girar'
            return
        self.twist.angular.z = self.vel_giro_inicial

    def planejar(self):
        self.twist = Twist()
        if (self.tempo_maximo_exploracao is not None and
                self.agora() - self.inicio_exploracao > self.tempo_maximo_exploracao):
            self.resultado = 'tempo_esgotado_sem_saida'
            self.robot_state = 'stop'
            return
        agora = self.agora()
        if self.falhas > 0 and agora - self.ultimo_planejamento < 0.5:
            return
        if self._planejar_quadrado():
            self.falhas = 0
            self.ultimo_planejamento = agora
            self.robot_state = 'seguir'
            return
        self.falhas += 1
        self.ultimo_planejamento = agora

    def iniciar_varredura_saida(self):
        self.angulo_varredura = 0.0
        self.yaw_varredura_anterior = self.yaw
        self.inicio_estado = self.agora()
        self.robot_state = 'varrer_saida'
        print('[EXPLORAR] No objetivo: varredura 360° '
              f'a {self.vel_varredura:.1f} rad/s procurando a tag de saída.')

    def varrer_saida(self):
        self.twist = Twist()
        agora = self.agora()
        if self.pose_ok:
            delta_yaw = np.arctan2(
                np.sin(self.yaw - self.yaw_varredura_anterior),
                np.cos(self.yaw - self.yaw_varredura_anterior))
            if delta_yaw > 0:
                self.angulo_varredura += delta_yaw
            self.yaw_varredura_anterior = self.yaw
        terminou_por_angulo = self.angulo_varredura >= 2 * np.pi
        terminou_por_tempo = agora - self.inicio_estado >= self.tempo_varredura_max
        if terminou_por_angulo or terminou_por_tempo:
            if terminou_por_tempo and not terminou_por_angulo:
                print('[EXPLORAR] Varredura em FIM atingiu o tempo limite '
                      'sem detectar a saída.')
            else:
                print('[EXPLORAR] Varredura em FIM concluída; saída não vista.')
            self.iniciar_busca_saida()
            return
        self.twist.angular.z = self.vel_varredura

    def iniciar_busca_saida(self):
        print('[EXPLORAR] Retomando a exploração para localizar a saída.')
        self.alvo = None
        self.caminho = []
        self.quadrado_alvo = None
        self.tipo_alvo_atual = None
        self.fim = None
        self.falhas = 0
        self.ultimo_planejamento = 0.0
        self.buscar_saida_ativo = True
        self.robot_state = 'buscar_saida'

    def buscar_saida(self):
        self.twist = Twist()
        agora = self.agora()
        if (self.tempo_maximo_exploracao is not None and
                agora - self.inicio_exploracao > self.tempo_maximo_exploracao):
            self.resultado = 'tempo_esgotado_sem_saida'
            self.robot_state = 'stop'
            return
        if self.falhas > 0 and agora - self.ultimo_planejamento < 0.5:
            return
        if self._planejar_quadrado():
            self.falhas = 0
            self.ultimo_planejamento = agora
            self.robot_state = 'seguir'
            return
        if self.calcular_plano():
            self.falhas = 0
            self.ultimo_planejamento = agora
            self.robot_state = 'seguir'
            return
        self.falhas += 1
        self.ultimo_planejamento = agora
        if self.falhas > 60:
            print('[EXPLORAR] Busca pela saída esgotada; encerrando.')
            self.resultado = 'saida_nao_encontrada'
            self.robot_state = 'stop'

    def seguir(self):
        self.twist = Twist()
        agora = self.agora()
        if agora - self.inicio_alvo > self.tempo_maximo_alvo:
            if self.tipo_alvo_atual == 'quadrado' and self.quadrado_alvo is not None:
                self.quadrados_pendentes.discard(self.quadrado_alvo)
            self.proibir_alvo()
            self.quadrado_alvo = None
            self.robot_state = self._proximo_planejamento()
            return
        if agora - self.ultimo_planejamento > self.tempo_replanejar:
            if self.tipo_alvo_atual not in ('quadrado', 'retorno_quadrante'):
                if not self.calcular_plano(manter_alvo=True):
                    self.robot_state = self._proximo_planejamento()
                    return
        while len(self.caminho) > 1 and \
                np.hypot(self.caminho[0][0] - self.x,
                         self.caminho[0][1] - self.y) < self.tolerancia_ponto:
            self.caminho.pop(0)
        if len(self.caminho) == 0:
            self.robot_state = self._proximo_planejamento()
            return
        fx, fy = self.caminho[-1]
        dist_alvo = np.hypot(fx - self.x, fy - self.y)
        if len(self.caminho) == 1 and dist_alvo < 2 * self.tolerancia_alvo:
            if self.tipo_alvo_atual == 'retorno_quadrante':
                if self.quadrado_alvo is not None:
                    self.quadrado_atual = self.quadrado_alvo
                self.alvo = None
                self.caminho = []
                self.quadrado_alvo = None
                self.tipo_alvo_atual = None
                self.robot_state = self._proximo_planejamento()
                return
            if self.tipo_alvo_atual == 'quadrado':
                if self.quadrado_alvo is not None:
                    self.quadrado_atual = self.quadrado_alvo
                    self._registrar_quadrado_visitado(self.quadrado_atual)
                    self.quadrados_pendentes.discard(self.quadrado_atual)
                self.alvo = None
                self.caminho = []
                self.quadrado_alvo = None
                self.tipo_alvo_atual = None
                self.robot_state = self._proximo_planejamento()
                return
            ainda_tem_desc = False
            if self.alvo is not None:
                ai, aj = self.mapa.mundo_para_celula(*self.alvo)
                if self.mapa.dentro(ai, aj):
                    janela = self.mapa.nao_explorado_significativo[
                        max(0, ai - 3):ai + 4, max(0, aj - 3):aj + 4]
                    ainda_tem_desc = janela.any()
            if ainda_tem_desc and dist_alvo > self.tolerancia_alvo:
                pass
            else:
                self.proibir_alvo()
                self.robot_state = self._proximo_planejamento()
                return
        mira = self.caminho[-1]
        for p in self.caminho:
            if np.hypot(p[0] - self.x, p[1] - self.y) >= self.lookahead:
                mira = p
                break
        erro = np.arctan2(mira[1] - self.y, mira[0] - self.x) - self.yaw
        erro = np.arctan2(np.sin(erro), np.cos(erro))
        rot = max(-self.max_rot, min(self.max_rot, self.kp_ang * erro))
        if abs(erro) > self.ang_girar_parado:
            vel = 0.0
        else:
            vel = self.vel_max * (1 - abs(erro) / self.ang_girar_parado)
        frente = self.distancia_livre_frente()
        travado = False
        if vel < 0.04 or self.ref_pos is None:
            self.ref_pos = (self.x, self.y)
            self.ref_tempo = agora
        elif np.hypot(self.x - self.ref_pos[0], self.y - self.ref_pos[1]) > self.deslocamento_minimo:
            self.ref_pos = (self.x, self.y)
            self.ref_tempo = agora
        elif agora - self.ref_tempo > self.tempo_travado:
            travado = True
        if (frente < self.dist_parada and vel > 0) or travado:
            self.recuos += 1
            if self.recuos >= 2:
                self.proibir_alvo()
            self.ref_pos = None
            self.inicio_estado = agora
            self.robot_state = 'recuar'
            return
        if frente < self.dist_lenta:
            vel = min(vel, self.vel_lenta)
        self.twist.linear.x = vel
        self.twist.angular.z = rot
        self.desenhar_mapa()

    def recuar(self):
        self.twist = Twist()
        d_atras = self.menor_distancia(np.pi, np.radians(30))
        if d_atras > 0.15:
            self.twist.linear.x = -self.vel_recuo
        if self.agora() - self.inicio_estado > self.tempo_recuo:
            self.robot_state = self._proximo_planejamento()

    # ==================================================================
    # Passo 4 + 6: captura do creeper com garra não-bloqueante
    # ==================================================================
    def pegar_creeper(self):
        agora = self.agora()
        self.twist = Twist()

        # ---- alinhar ----
        if self.fase_creeper == 'alinhar':
            if self.creeper_alvo is None:
                self._registrar_falha_creeper('creeper_alvo vazio em alinhar')
                return
            if (self.tempo_ultimo_creeper is None or
                    agora - self.tempo_ultimo_creeper > self.tolerancia_perder_alvo):
                self._registrar_falha_creeper('alvo perdido em alinhar')
                return
            erro_norm = (self.w - self.creeper_alvo['tag_x']) / self.w
            if abs(self.w - self.creeper_alvo['tag_x']) < 40:
                print(f'[EXPLORAR] alinhado (dist={self.creeper_alvo["distancia"]:.2f}m) '
                      f'-> aproximar')
                self.pose_inicio_aprox = (self.x, self.y)
                self.yaw_inicio_aprox = self.yaw
                self.dist_alvo_creeper = max(
                    0.0, self.creeper_alvo['distancia'] - self.dist_final_creeper)
                self.tempo_inicio_aproximar = agora
                self.fase_creeper = 'aproximar'
                return
            self.twist.angular.z = max(-self.max_rot_creeper,
                                       min(self.max_rot_creeper,
                                           self.kp_ang_tag * erro_norm))
            return

        # ---- aproximar ----
        if self.fase_creeper == 'aproximar':
            if self.pose_inicio_aprox is None:
                self.pose_inicio_aprox = (self.x, self.y)
                self.yaw_inicio_aprox = self.yaw
                self.dist_alvo_creeper = max(
                    0.0, self.creeper_alvo['distancia'] - self.dist_final_creeper)
                self.tempo_inicio_aproximar = agora
                return
            if (self.tempo_inicio_aproximar is not None and
                    agora - self.tempo_inicio_aproximar > self.tempo_max_aproximar):
                self._registrar_falha_creeper('timeout em aproximar')
                return
            if self.creeper_alvo is not None and \
                    self.creeper_alvo['distancia'] <= self.dist_final_creeper:
                print(f'[EXPLORAR] CHEGOU (tag d={self.creeper_alvo["distancia"]:.2f}m '
                      f'≤ {self.dist_final_creeper:.2f}m) -> garra')
                self.fase_creeper = 'garra'
                return
            d_odom = np.hypot(self.x - self.pose_inicio_aprox[0],
                              self.y - self.pose_inicio_aprox[1])
            if d_odom >= self.dist_alvo_creeper - 0.02:
                print(f'[EXPLORAR] CHEGOU (odom d={d_odom:.2f}m) -> garra')
                self.fase_creeper = 'garra'
                return
            if self.creeper_alvo is not None and \
                    agora - self.tempo_ultimo_creeper < 1.0:
                erro_norm = (self.w - self.creeper_alvo['tag_x']) / self.w
                self.twist.angular.z = max(-self.max_rot_creeper,
                                           min(self.max_rot_creeper,
                                               self.kp_ang_tag * erro_norm))
            else:
                erro_yaw = np.arctan2(np.sin(self.yaw_inicio_aprox - self.yaw),
                                      np.cos(self.yaw_inicio_aprox - self.yaw))
                self.twist.angular.z = max(-self.max_rot_creeper,
                                           min(self.max_rot_creeper,
                                               self.kp_ang * erro_yaw))
            restante = max(0.0, self.dist_alvo_creeper - d_odom)
            vel = min(self.vel_max_aprox, 0.4 * restante + 0.04)
            frente = self.distancia_livre_frente()
            if frente < self.freio_laser_lento:
                vel = min(vel, 0.06)
            if frente < self.freio_laser_parado:
                vel = 0.0
            self.twist.linear.x = max(0.0, vel)
            return

        # ---- garra: enfileira (não bloqueia) ----
        if self.fase_creeper == 'garra':
            print('[EXPLORAR] === captura: preparando a garra ===')
            self.twist = Twist()
            self.cmd_vel_pub.publish(self.twist)
            if self.modo_fisico:
                self.controla_garra('frente')
                self.controla_garra('frente')
                self.controla_garra('abrir')
                self.controla_garra('abrir')
            self.pose_inicio_avanco_final = (self.x, self.y)
            self.yaw_inicio_avanco_final = self.yaw
            self.tempo_inicio_avanco_final = self.agora()
            self._garra_wait_inicio = self.agora()
            self.fase_creeper = 'garra_aguardar'
            return

        # ---- aguarda fila da garra esvaziar ----
        if self.fase_creeper == 'garra_aguardar':
            if self.modo_fisico and self.garra_ocupada():
                if (self._garra_wait_inicio is not None and
                        self.agora() - self._garra_wait_inicio > self._garra_wait_timeout):
                    print('[EXPLORAR] AVISO: timeout aguardando garra abrir; '
                          'prosseguindo mesmo assim.')
                else:
                    return
            print(f'[EXPLORAR] Garra aberta; avançando '
                  f'{self.avanco_final_creeper * 100:.1f} cm até o creeper.')
            self.fase_creeper = 'avancar_final'
            return

        # ---- avanço final ----
        if self.fase_creeper == 'avancar_final':
            d = np.hypot(self.x - self.pose_inicio_avanco_final[0],
                         self.y - self.pose_inicio_avanco_final[1])
            frente = self.distancia_livre_frente()
            motivo = None
            if d >= self.avanco_final_creeper:
                motivo = f'andou {d * 100:.1f} cm'
            elif frente < self.freio_avanco_final:
                motivo = f'laser {frente:.2f}m à frente'
            elif agora - self.tempo_inicio_avanco_final > self.tempo_max_avanco_final:
                motivo = f'timeout (andou {d * 100:.1f} cm)'
            if motivo is None:
                erro_yaw = np.arctan2(
                    np.sin(self.yaw_inicio_avanco_final - self.yaw),
                    np.cos(self.yaw_inicio_avanco_final - self.yaw))
                self.twist.linear.x = self.vel_avanco_final
                self.twist.angular.z = max(-self.max_rot_creeper,
                                           min(self.max_rot_creeper,
                                               self.kp_ang * erro_yaw))
                return
            print(f'[EXPLORAR] Avanço final concluído ({motivo}) -> fechando.')
            self.twist = Twist()
            self.fase_creeper = 'fechar'
            return

        # ---- fechar: enfileira ----
        if self.fase_creeper == 'fechar':
            self.twist = Twist()
            self.cmd_vel_pub.publish(self.twist)
            if self.modo_fisico:
                self.controla_garra('fechar')
                self.controla_garra('fechar')
                self.controla_garra('cima')
            self._garra_wait_inicio = self.agora()
            self.fase_creeper = 'fechar_aguardar'
            return

        # ---- aguarda fechamento, finaliza missão de captura ----
        if self.fase_creeper == 'fechar_aguardar':
            if self.modo_fisico and self.garra_ocupada():
                if (self._garra_wait_inicio is not None and
                        self.agora() - self._garra_wait_inicio > self._garra_wait_timeout):
                    print('[EXPLORAR] AVISO: timeout aguardando garra fechar; '
                          'prosseguindo mesmo assim.')
                else:
                    return
            if self.modo_fisico:
                print('[EXPLORAR] Creeper CAPTURADO (físico).')
            else:
                print('[EXPLORAR] Creeper CAPTURADO (simulado — sem garra).')
            self.resultado = 'creeper_capturado'
            self.creeper_capturado = True
            self.fase_creeper = 'capturado'
            self.tempo_inicio_aproximar = None
            self.inicio_alvo = agora
            # NOVO: aumenta o raio efetivo em 6 cm (payload do creeper).
            # Recalcula navegável e custo — a partir daqui o planejador evita
            # corredores mais estreitos do que 2*(raio_robo + 0.06).
            self.mapa.raio_robo = self._raio_robo_original + 0.06
            self.mapa._atualizar_camadas()
            print(f'[EXPLORAR] Raio efetivo: {self._raio_robo_original:.3f}m '
                f'-> {self.mapa.raio_robo:.3f}m (+0.06m pelo creeper)')

            print('[EXPLORAR] Retomando a exploração para achar a tag secreta '
                'e a saída.')
            self.robot_state = 'planejar'
            return

    # ------------------------------------------------------------------
    # Encerramento
    # ------------------------------------------------------------------
    def _log_resumo_final(self):
        """Passo 6: resumo final dos alvos/missão para validação."""
        sep = '=' * 60
        print(sep)
        print('[EXPLORAR][RESUMO FINAL]')
        print(f'  resultado: {self.resultado}')
        print(f'  creeper_alvo: id={self.id_alvo} cor={self.cor_alvo} '
              f'fisico={self.modo_fisico}')
        print(f'  creeper_capturado: {self.creeper_capturado}')
        print(f'  creeper_falhou: {self.creeper_falhou}')
        print(f'  tentativas_creeper: {self.tentativas_creeper}/'
              f'{self.max_tentativas_creeper}')
        info = self.tag_secreta_info
        if info is None:
            print('  tag_secreta: não encontrada')
        else:
            if info.get('x_map') is not None:
                pos_txt = (f'({info["x_map"]:.2f}, {info["y_map"]:.2f})')
            else:
                pos_txt = 'sem posição (pose/câmera indisponíveis)'
            print(f'  tag_secreta: id={info["id"]} '
                  f'pos_map={pos_txt} '
                  f'dist={info["distancia"]:.2f}m '
                  f'leituras={info["leituras"]}')
        if self.tag_saida_atual is not None:
            print(f'  tag_saida: dist={self.tag_saida_atual[0]:.2f}m '
                  f'cx={self.tag_saida_atual[1]}')
        else:
            print('  tag_saida: não vista')
        print(f'  pose_final: x={self.x:.2f} y={self.y:.2f} '
              f'yaw={np.degrees(self.yaw):.1f}°')
        print(f'  quadrantes_visitados: {len(self.quadrados_visitados)} '
              f'pendentes: {len(self.quadrados_pendentes)}')
        print(f'  usar_area_rota: {self.usar_area_rota}')
        print(sep)

    def stop(self):
        self.twist = Twist()
        print(f'[DEBUG][stop] resultado="{self.resultado}"')
        self._log_resumo_final()
        try:
            cv2.destroyWindow(self.janela_creeper)
        except Exception:
            pass
        if self.timer is not None:
            self.timer.cancel()
            self.timer = None
        self.robot_state = 'done'

    def done(self):
        self.twist = Twist()

    def control(self):
        if self.pose_ok and self.partida is None:
            self.partida = (self.x, self.y)
            print(f'[EXPLORAR] Partida travada em '
                  f'({self.x:.2f},{self.y:.2f})')

        if self.pose_ok and self.mapa.pronto:
            self.mapa.registrar_visita(self.x, self.y)


        if self.robot_state != self._last_state:
            print(f'[DEBUG][control] {self._last_state} -> {self.robot_state}')
            if self._last_state == 'pegar_creeper':
                try:
                    cv2.destroyWindow(self.janela_creeper)
                except Exception:
                    pass
            self._last_state = self.robot_state

        self.state_machine[self.robot_state]()
        self.cmd_vel_pub.publish(self.twist)

    # ------------------------------------------------------------------
    # Passo 3: navegação para alvo dinâmico (ir_para_objetivo / voltar)
    # ------------------------------------------------------------------
    def voltar(self):
        """Estado 'voltar' e 'ir_para_objetivo' (ambos mapeiam para cá).

        - 'voltar': fallback de tempo excedido; para ao chegar no alvo.
        - 'ir_para_objetivo': após creeper + tag secreta; escolhe um alvo
          exploratório dinâmico, navega até ele, dispara varredura 360°
          procurando a saída. Se a varredura não achar, `iniciar_busca_saida`
          retoma a exploração.
        """
        self.twist = Twist()
        if not self.pose_ok or not self.mapa.pronto:
            print('[EXPLORAR] AVISO: pose/mapa indisponíveis; aguardando.')
            return

        if self.fim is None:
            self.fim = self._escolher_fim_dinamico()
            if self.fim is None:
                print('[EXPLORAR] Sem alvo exploratório no momento; '
                      'iniciando varredura 360° e busca pela saída.')
                self.iniciar_varredura_saida()
                return
            print(f'[EXPLORAR] Novo alvo exploratório: '
                  f'({self.fim[0]:.2f},{self.fim[1]:.2f})')

        dist_fim = np.hypot(self.x - self.fim[0], self.y - self.fim[1])
        if dist_fim < self.tolerancia_fim:
            if self.tipo_alvo_atual == 'quadrado' and self.quadrado_alvo is not None:
                self.quadrado_atual = self.quadrado_alvo
                self._registrar_quadrado_visitado(self.quadrado_atual)
                self.quadrados_pendentes.discard(self.quadrado_atual)
            if self.robot_state == 'ir_para_objetivo':
                self.fim = None
                self.caminho = []
                self.alvo = None
                self.quadrado_alvo = None
                self.tipo_alvo_atual = None
                self.iniciar_varredura_saida()
            else:
                self.resultado = 'fim'
                self.robot_state = 'stop'
            return

        agora = self.agora()
        if (not self.caminho or
                agora - self.ultimo_planejamento > self.tempo_replanejar):
            self.ultimo_planejamento = agora
            i, j = self.mapa.mundo_para_celula(*self.fim)
            alvo_cel = self.mapa.celula_navegavel_proxima(i, j, raio=0.5)
            ii, jj = self.mapa.mundo_para_celula(self.x, self.y)
            ini_cel = self.mapa.celula_navegavel_proxima(ii, jj, raio=0.5)
            if alvo_cel is None or ini_cel is None:
                print('[EXPLORAR] AVISO: alvo inacessível; escolhendo outro.')
                self.fim = None
                self.caminho = []
                return
            if not self.mapa.dijkstra(ini_cel, self._mascara_area_rota()):
                print('[EXPLORAR] AVISO: início em área proibida; escolhendo outro.')
                self.fim = None
                self.caminho = []
                return
            caminho = self.mapa.caminho_ate(alvo_cel)
            if caminho is None:
                print('[EXPLORAR] AVISO: caminho indisponível; escolhendo outro.')
                self.fim = None
                self.caminho = []
                return
            self.caminho = caminho
            self.alvo = self.mapa.celula_para_mundo(*alvo_cel)

        while len(self.caminho) > 1 and \
                np.hypot(self.caminho[0][0] - self.x,
                         self.caminho[0][1] - self.y) < self.tolerancia_ponto:
            self.caminho.pop(0)
        if len(self.caminho) == 0:
            print('[EXPLORAR] AVISO: caminho vazio; escolhendo outro.')
            self.fim = None
            self.caminho = []
            return

        mira = self.caminho[-1]
        for p in self.caminho:
            if np.hypot(p[0] - self.x, p[1] - self.y) >= self.lookahead:
                mira = p
                break
        erro = np.arctan2(mira[1] - self.y, mira[0] - self.x) - self.yaw
        erro = np.arctan2(np.sin(erro), np.cos(erro))
        rot = max(-self.max_rot, min(self.max_rot, self.kp_ang * erro))
        if abs(erro) > self.ang_girar_parado:
            vel = 0.0
        else:
            vel = self.vel_max * (1 - abs(erro) / self.ang_girar_parado)
        frente = self.distancia_livre_frente()
        if frente < self.dist_lenta:
            vel = min(vel, self.vel_lenta)
        self.twist.linear.x = vel
        self.twist.angular.z = rot
        self.desenhar_mapa()


# ----------------------------------------------------------------------
# Entry point
# ----------------------------------------------------------------------
def _parse_kwargs_cli(argv):
    """Aceita `key:=value` ou `key:value` como argumentos livres."""
    kwargs = {}
    tipos = {
        'id_alvo': str,
        'cor_alvo': str,
        'modo_fisico': _parse_bool,
        'id_tag_secreta': str,
        'id_tag_saida': str,
        'usar_area_rota': _parse_bool,
    }
    for arg in argv:
        if ':=' in arg:
            key, value = arg.split(':=', 1)
        elif ':' in arg and not arg.startswith('/'):
            key, value = arg.split(':', 1)
        else:
            continue
        key = key.lstrip('-').strip()
        if key not in tipos:
            continue
        try:
            kwargs[key] = tipos[key](value)
        except Exception:
            pass
    return kwargs


def main(args=None):
    rclpy.init(args=args)

    try:
        argv = rclpy.utilities.remove_ros_args(sys.argv)[1:]
    except Exception:
        argv = sys.argv[1:]
    kwargs = _parse_kwargs_cli(argv)

    # Normalização antecipada de vazios e cor
    for k in ('id_alvo', 'id_tag_secreta', 'id_tag_saida', 'cor_alvo'):
        if k in kwargs and kwargs[k] == '':
            kwargs[k] = None
    if 'cor_alvo' in kwargs:
        kwargs['cor_alvo'] = _normalizar_cor(kwargs['cor_alvo'])

    print(f'[EXPLORAR][main] kwargs={kwargs}')

    ros_node = Explorar(**kwargs)
    ros_node.reset()
    try:
        rclpy.spin(ros_node)
    except KeyboardInterrupt:
        pass
    if rclpy.ok():
        try:
            ros_node.cmd_vel_pub.publish(Twist())
        except Exception:
            pass
    ros_node.destroy_node()
    if rclpy.ok():
        rclpy.shutdown()
    cv2.destroyAllWindows()


if __name__ == '__main__':
    main()