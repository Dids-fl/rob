"""Visão: detecção de creepers, avisos de AprilTags e registro dos vistos.

Junção de detector_creeper.py, avisos_tags.py e registro_vistos.py.
"""
import threading
import time

import cv2
import numpy as np
from cv_bridge import CvBridge
from rclpy.qos import QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import CompressedImage
from robcomp_interfaces.msg import TaginfoArray

def normalizar_id(valor):
    """Normaliza IDs ROS que podem chegar como int, float ou texto."""
    texto = str(valor).strip()
    try:
        numero = float(texto)
        if np.isfinite(numero) and numero.is_integer():
            return str(int(numero))
    except (TypeError, ValueError):
        pass
    return texto


class DetectorCreeper():
    """Detector puro (CV): associa tags e cores de creeper numa imagem.
    Mantém a metodologia e os valores do pega_creeper.py."""

    def __init__(self):
        self.faixas = {
            'Vermelho': [
                (np.array([0, 150, 100]), np.array([12, 255, 255])),
                (np.array([167, 150, 100]), np.array([179, 255, 255])),
            ],
            'Azul': [
                (np.array([90, 150, 150]), np.array([140, 255, 255])),
            ],
            'Verde': [
                (np.array([45, 50, 50]), np.array([95, 255, 255])),
            ],
        }
        self.cores_bgr = {
            'Vermelho': (0, 0, 255),
            'Azul': (255, 0, 0),
            'Verde': (0, 255, 0),
        }
        self.kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        # 10.000 px só detectava o robô quando já estava muito perto.
        # A associação com a AprilTag filtra a maior parte dos falsos positivos.
        self.area_minima = 1200
        self.margem_angular = 30
        self.margem_centro = 40
        self.margem_caixa = 30

    def centros_por_cor(self, bgr):
        """Retorna {cor: [(cx, cy, contorno), ...]}"""
        hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
        centros = {}
        for nome, faixas in self.faixas.items():
            mask = np.zeros(hsv.shape[:2], np.uint8)
            for lower, upper in faixas:
                mask = cv2.bitwise_or(mask, cv2.inRange(hsv, lower, upper))
            mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, self.kernel)
            mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, self.kernel)
            contornos, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL,
                                            cv2.CHAIN_APPROX_SIMPLE)
            centros[nome] = []
            for contorno in contornos:
                if cv2.contourArea(contorno) > self.area_minima:
                    M = cv2.moments(contorno)
                    if M['m00'] == 0:
                        continue
                    cx = int(M['m10'] / M['m00'])
                    cy = int(M['m01'] / M['m00'])
                    centros[nome].append((cx, cy, contorno))
        return centros

    def associar_tags(self, centros, largura, tags_list):
        creepers = []
        for tag in tags_list:
            x = int(tag.center.x)
            y = int(tag.center.y)
            candidatos = []
            for nome, lista in centros.items():
                for (cx, cy, contorno) in lista:
                    dx = cx - x
                    dy = cy - y
                    # A tag fica na parte superior: o centro da cor deve estar
                    # abaixo dela e aproximadamente alinhado na vertical.
                    if dy <= 0:
                        continue
                    desvio_vertical = abs(np.degrees(np.arctan2(dx, dy)))
                    if desvio_vertical <= self.margem_angular:
                        candidatos.append(
                            (np.sqrt(dx ** 2 + dy ** 2), nome, (cx, cy), contorno))
            if not candidatos:
                continue
            _, nome, centro, contorno = min(candidatos, key=lambda item: item[0])
            creepers.append({
                'id': normalizar_id(tag.id),
                'color': nome,
                'tag_x': x,
                'tag_y': y,
                'color_center': centro,
                'contorno': contorno,
                'distancia': tag.distance,
                'largura': largura,
                'bbox': (min(x, centro[0]) - self.margem_caixa,
                         min(y, centro[1]) - self.margem_caixa,
                         max(x, centro[0]) + self.margem_caixa,
                         max(y, centro[1]) + self.margem_caixa),
            })
        return creepers

    def centralizado(self, c):
        return abs(c['tag_x'] - c['largura'] // 2) <= self.margem_centro

    def detectar(self, bgr, tags_list):
        centros = self.centros_por_cor(bgr)
        creepers = self.associar_tags(centros, bgr.shape[1], tags_list)
        return creepers, centros

    def desenhar(self, bgr, centros, creepers, tags_list):
        # contornos e centros de TODAS as cores detectadas
        for nome, lista in centros.items():
            cor = self.cores_bgr[nome]
            for (cx, cy, contorno) in lista:
                cv2.drawContours(bgr, [contorno], -1, cor, 2)
                cv2.circle(bgr, (cx, cy), 5, cor, -1)
        # centros das tags
        for tag in tags_list:
            x, y = int(tag.center.x), int(tag.center.y)
            cv2.circle(bgr, (x, y), 5, (150, 150, 0), -1)
            cv2.putText(bgr, f'id={normalizar_id(tag.id)}', (x + 6, y - 6),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (150, 150, 0), 1)
        # bbox de cada creeper associado
        for c in creepers:
            x1, y1, x2, y2 = c['bbox']
            cor = self.cores_bgr[c['color']]
            cv2.rectangle(bgr, (x1, y1), (x2, y2), cor, 1)
            cv2.putText(bgr, f"{c['id']} {c['color']}",
                        (x1, max(15, y1 - 5)), cv2.FONT_HERSHEY_SIMPLEX,
                        0.5, cor, 2)
        return bgr


class RegistroVistos:
    """Registro global (sem repetidos) das AprilTags e creepers vistos.

    É compartilhado entre o seguidor de linha e o explorador (mesmo processo),
    e desenhado numa janela própria do OpenCV: 'IDs Vistos'.
    """
    JANELA = 'IDs Vistos'

    def __init__(self):
        self._lock = threading.Lock()
        self._tags = []        # ids na ordem em que foram vistos pela primeira vez
        self._creepers = []    # (id, cor) na ordem em que foram vistos pela primeira vez

    def registrar_tags(self, tags):
        with self._lock:
            for tag in tags:
                tag_id = normalizar_id(tag.id)
                if tag_id not in self._tags:
                    self._tags.append(tag_id)
                    print(f'[VISTOS] Nova AprilTag: {tag_id}', flush=True)

    def registrar_creepers(self, creepers):
        with self._lock:
            for c in creepers:
                chave = (normalizar_id(c['id']), c['color'])
                if chave not in self._creepers:
                    self._creepers.append(chave)
                    print(f'[VISTOS] Novo creeper: id={chave[0]} cor={chave[1]}',
                          flush=True)

    @staticmethod
    def _ordenar(valor):
        try:
            return (0, float(valor), '')
        except (TypeError, ValueError):
            return (1, 0.0, str(valor))

    def desenhar(self):
        """Desenha a janela com as listas (chamar antes de cv2.waitKey)."""
        with self._lock:
            tags = sorted(self._tags, key=self._ordenar)
            creepers = sorted(self._creepers,
                              key=lambda c: (self._ordenar(c[0]), c[1]))

        cores = {
            'Vermelho': (0, 0, 255),
            'Azul': (255, 0, 0),
            'Verde': (0, 255, 0),
        }
        linhas = max(len(tags), len(creepers), 1)
        altura = 70 + 26 * linhas
        img = np.full((altura, 460, 3), 30, np.uint8)
        fonte = cv2.FONT_HERSHEY_SIMPLEX

        cv2.putText(img, f'AprilTags ({len(tags)})', (10, 28), fonte, 0.65,
                    (255, 255, 255), 2, cv2.LINE_AA)
        cv2.putText(img, f'Creepers ({len(creepers)})', (230, 28), fonte, 0.65,
                    (255, 255, 255), 2, cv2.LINE_AA)
        cv2.line(img, (10, 40), (450, 40), (120, 120, 120), 1)
        cv2.line(img, (220, 10), (220, altura - 10), (120, 120, 120), 1)

        y = 66
        for tag_id in tags:
            cv2.putText(img, f'id {tag_id}', (14, y), fonte, 0.6,
                        (150, 230, 255), 1, cv2.LINE_AA)
            y += 26

        y = 66
        for tag_id, cor in creepers:
            bgr = cores.get(cor, (255, 255, 255))
            cv2.circle(img, (240, y - 6), 7, bgr, -1)
            cv2.putText(img, f'id {tag_id} - {cor}', (254, y), fonte, 0.6,
                        (230, 230, 230), 1, cv2.LINE_AA)
            y += 26

        cv2.imshow(self.JANELA, img)


# Instância única, usada por AvisosTags, SeguidorLinha e Explorar.
registro_vistos = RegistroVistos()


class AvisosTags:
    def __init__(self):
        self.papeis = {}
        self.ultima_vista = {}
        self.avisos = {}

    def observar(self, tags):
        agora = time.monotonic()
        registro_vistos.registrar_tags(tags)
        for tag in tags:
            tag_id = normalizar_id(tag.id)
            anterior = self.ultima_vista.get(tag_id)
            self.ultima_vista[tag_id] = agora
            if anterior is not None and agora - anterior < 2.0:
                continue
            papel = self.papeis.get(tag_id)
            rotulo = f' ({papel})' if papel else ''
            texto = f'AprilTag {tag_id}{rotulo} vista'
            self.avisos[tag_id] = (agora + 4.0, texto)
            print(f'[TAGS] {texto}', flush=True)

    def desenhar(self, imagem):
        agora = time.monotonic()
        self.avisos = {tag_id: aviso for tag_id, aviso in self.avisos.items()
                       if aviso[0] > agora}
        y = imagem.shape[0] - 8
        for _, texto in reversed(sorted(self.avisos.values())):
            if y < 24:
                break
            cv2.rectangle(imagem, (4, y - 22), (imagem.shape[1] - 4, y + 3),
                          (37, 52, 35), -1)
            cv2.putText(imagem, texto, (10, y - 3), cv2.FONT_HERSHEY_SIMPLEX,
                        0.55, (190, 255, 191), 1, cv2.LINE_AA)
            y -= 28
