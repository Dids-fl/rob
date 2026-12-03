import heapq
import numpy as np
import cv2


class Mapa():

    def __init__(self):
        self.limiar_livre = 25
        self.limiar_ocupado = 65
        self.raio_robo = 0.10
        self.margem_preferida = 0.20
        self.peso_parede = 6.0
        self.tamanho_minimo_fronteira = 1
        self.area_minima_fronteira = 0.03  # m²
        self.area_minima_desconhecida = 0.04  # m²
        self.peso_tamanho = 0.10
        self.tamanho_maximo_bonus = 20
        self.penalidade_volta = 6.0
        self.penalidade_visita = 6.0
        self.raio_visita = 0.12
        self.passo_amostra_visita = 0.10
        self.raio_ban = 0.05

        self.pronto = False
        self.vizinhos = [(-1, 0, 1.0), (1, 0, 1.0), (0, -1, 1.0), (0, 1, 1.0),
                         (-1, -1, 1.414), (-1, 1, 1.414),
                         (1, -1, 1.414), (1, 1, 1.414)]

        self._mascara_params = None
        self.fronteiras_memoria = []
        self._area_estimada = None

        # cache de quinas (recalculado a cada mapa)
        self._grid_contador = 0
        self.visitas_mundo = []
        self._chaves_visita = set()
        self.mascara_visitada = None
        self._fronteiras_cache_grid = -1
        self._fronteiras_cache = []
        # Referência canônica do mapa: cresce por expansão, nunca acompanha
        # recortes ou mudanças de origem publicados pelo SLAM.
        self.frame_ox = None
        self.frame_oy = None
        self.frame_yaw = 0.0
        self.offset_i = 0
        self.offset_j = 0
        self._ultima_geometria_entrada = None
        self._ultimo_grid_entrada = None

    def atualizar(self, msg):
        info = msg.info
        grid = np.array(msg.data, dtype=np.int16).reshape(info.height, info.width)
        q = info.origin.orientation
        origem_yaw = np.arctan2(
            2.0 * (q.w * q.z + q.x * q.y),
            1.0 - 2.0 * (q.y * q.y + q.z * q.z))
        self.atualizar_grid(grid, info.resolution,
                            info.origin.position.x, info.origin.position.y,
                            origem_yaw)

    def atualizar_grid(self, grid, resolucao, origem_x, origem_y,
                       origem_yaw=0.0):
        entrada = np.asarray(grid, dtype=np.int16)
        resolucao = float(resolucao)
        origem_x, origem_y = float(origem_x), float(origem_y)
        origem_yaw = float(origem_yaw)
        geometria = (entrada.shape, resolucao, origem_x, origem_y, origem_yaw)
        if (self._ultima_geometria_entrada == geometria and
                self._ultimo_grid_entrada is not None and
                np.array_equal(entrada, self._ultimo_grid_entrada)):
            return False

        primeira = not self.pronto
        if primeira:
            self.res = resolucao
            self.frame_ox, self.frame_oy = origem_x, origem_y
            self.frame_yaw = origem_yaw
            self.origem_yaw = self.frame_yaw
            self.offset_i = self.offset_j = 0
            self.grid = np.full(entrada.shape, -1, dtype=np.int16)
            self.altura, self.largura = entrada.shape

        # Projeta cada célula da mensagem para o referencial imutável do mapa.
        linhas, colunas = np.indices(entrada.shape, dtype=np.float64)
        x_in = (colunas + 0.5) * resolucao
        y_in = (linhas + 0.5) * resolucao
        ci, si = np.cos(origem_yaw), np.sin(origem_yaw)
        x_mundo = origem_x + ci * x_in - si * y_in
        y_mundo = origem_y + si * x_in + ci * y_in
        dx, dy = x_mundo - self.frame_ox, y_mundo - self.frame_oy
        cf, sf = np.cos(self.frame_yaw), np.sin(self.frame_yaw)
        x_frame = cf * dx + sf * dy
        y_frame = -sf * dx + cf * dy
        colunas_logicas = np.floor(x_frame / self.res + 1e-9).astype(np.int64)
        linhas_logicas = np.floor(y_frame / self.res + 1e-9).astype(np.int64)

        min_i = min(-self.offset_i, int(linhas_logicas.min()))
        max_i = max(self.altura - 1 - self.offset_i,
                    int(linhas_logicas.max()))
        min_j = min(-self.offset_j, int(colunas_logicas.min()))
        max_j = max(self.largura - 1 - self.offset_j,
                    int(colunas_logicas.max()))
        novo_offset_i = -min_i
        novo_offset_j = -min_j
        nova_altura = max_i - min_i + 1
        nova_largura = max_j - min_j + 1
        expandiu = nova_altura != self.altura or nova_largura != self.largura
        if expandiu:
            pad_top = nova_altura - self.altura - (novo_offset_i - self.offset_i)
            pad_right = nova_largura - self.largura - (novo_offset_j - self.offset_j)
            self.grid = np.pad(
                self.grid,
                ((novo_offset_i - self.offset_i, pad_top),
                 (novo_offset_j - self.offset_j, pad_right)),
                mode='constant', constant_values=-1)
            self.altura, self.largura = nova_altura, nova_largura
            self.offset_i, self.offset_j = novo_offset_i, novo_offset_j

        # A origem física acompanha somente a expansão do array. A referência
        # canônica acima permanece fixa e os índices lógicos não mudam.
        self.ox = self.frame_ox + cf * (-self.offset_j * self.res) - sf * (
            -self.offset_i * self.res)
        self.oy = self.frame_oy + sf * (-self.offset_j * self.res) + cf * (
            -self.offset_i * self.res)

        # Reprojeta os centros do mapa canônico para a grade recebida. O
        # referencial e o tamanho do array permanecem estáveis, mas cada leitura
        # conhecida pode corrigir uma célula antes classificada incorretamente.
        linhas_destino, colunas_destino = np.indices(
            self.grid.shape, dtype=np.float64)
        x_frame_destino = ((colunas_destino - self.offset_j + 0.5) * self.res)
        y_frame_destino = ((linhas_destino - self.offset_i + 0.5) * self.res)
        x_mundo_destino = (self.frame_ox + cf * x_frame_destino -
                           sf * y_frame_destino)
        y_mundo_destino = (self.frame_oy + sf * x_frame_destino +
                           cf * y_frame_destino)
        dx_entrada = x_mundo_destino - origem_x
        dy_entrada = y_mundo_destino - origem_y
        ce, se = np.cos(origem_yaw), np.sin(origem_yaw)
        x_entrada = ce * dx_entrada + se * dy_entrada
        y_entrada = -se * dx_entrada + ce * dy_entrada
        colunas_entrada = np.floor(
            x_entrada / resolucao + 1e-9).astype(np.int64)
        linhas_entrada = np.floor(
            y_entrada / resolucao + 1e-9).astype(np.int64)
        cobertas = ((linhas_entrada >= 0) &
                    (linhas_entrada < entrada.shape[0]) &
                    (colunas_entrada >= 0) &
                    (colunas_entrada < entrada.shape[1]))
        leituras = entrada[linhas_entrada[cobertas],
                           colunas_entrada[cobertas]]
        # -1 significa sem leitura atual; conserva o último valor conhecido.
        conhecidas = cobertas.copy()
        conhecidas[cobertas] = leituras >= 0
        mudou = False
        if conhecidas.any():
            valores_atuais = np.full(self.grid.shape, -1, dtype=np.int16)
            valores_atuais[cobertas] = leituras
            mudou = bool(np.any(conhecidas &
                                (self.grid != valores_atuais)))
            if mudou:
                self.grid[conhecidas] = valores_atuais[conhecidas]

        self._ultima_geometria_entrada = geometria
        self._ultimo_grid_entrada = entrada.copy()
        if not primeira and not expandiu and not mudou:
            return False

        self._atualizar_camadas()
        self._grid_contador += 1
        self._quinas_versao_grid = -1
        if expandiu or self.mascara_visitada is None:
            self._reconstruir_mascara_visitas()
        self._fronteiras_cache_grid = -1
        return True

    def _atualizar_camadas(self):
        self.desconhecido = self.grid < 0
        self.livre = (self.grid >= 0) & (self.grid < self.limiar_livre)
        self.ocupado = self.grid >= self.limiar_ocupado
        self.incerto = ((self.grid >= self.limiar_livre) &
                        (self.grid < self.limiar_ocupado))
        self.desconhecido_significativo = self._filtrar_componentes_pequenos(
            self.desconhecido, self.area_minima_desconhecida)
        self.incerto_significativo = self._filtrar_componentes_pequenos(
            self.incerto, self.area_minima_desconhecida)
        self.nao_explorado_significativo = (
            self.desconhecido_significativo | self.incerto_significativo)

        nao_ocupado = (~self.ocupado).astype(np.uint8)
        self.dist_parede = cv2.distanceTransform(nao_ocupado, cv2.DIST_L2, 5) * self.res
        self.navegavel = self.livre & (self.dist_parede > self.raio_robo)

        excesso = np.clip(self.margem_preferida - self.dist_parede, 0, None)
        self.custo = 1.0 + self.peso_parede * excesso / self.margem_preferida
        self.pronto = True

        self._area_estimada = self._calcular_area_estimada(margem=0.5)

    def _filtrar_componentes_pequenos(self, mascara, area_minima):
        if not mascara.any():
            return mascara.copy()
        n, rotulos, stats, _ = cv2.connectedComponentsWithStats(
            mascara.astype(np.uint8), connectivity=8)
        minimo = max(1, int(np.ceil(area_minima / (self.res ** 2))))
        manter = np.zeros(n, dtype=bool)
        manter[1:] = stats[1:, cv2.CC_STAT_AREA] >= minimo
        return manter[rotulos]

    def mundo_para_celula(self, x, y):
        dx = x - self.ox
        dy = y - self.oy
        c = np.cos(self.origem_yaw)
        s = np.sin(self.origem_yaw)
        x_local = c * dx + s * dy
        y_local = -s * dx + c * dy
        j = int(np.floor(x_local / self.res))
        i = int(np.floor(y_local / self.res))
        return i, j

    def celula_para_mundo(self, i, j):
        x_local = (j + 0.5) * self.res
        y_local = (i + 0.5) * self.res
        c = np.cos(self.origem_yaw)
        s = np.sin(self.origem_yaw)
        x = self.ox + c * x_local - s * y_local
        y = self.oy + s * x_local + c * y_local
        return x, y

    def mundo_para_mapa_local(self, x, y):
        """Converte para coordenadas fixas do próprio mapa, não do robô."""
        dx, dy = x - self.frame_ox, y - self.frame_oy
        c = np.cos(self.frame_yaw)
        s = np.sin(self.frame_yaw)
        return c * dx + s * dy, -s * dx + c * dy

    def mapa_local_para_mundo(self, x, y):
        c = np.cos(self.frame_yaw)
        s = np.sin(self.frame_yaw)
        return (self.frame_ox + c * x - s * y,
                self.frame_oy + s * x + c * y)

    def dentro(self, i, j):
        return 0 <= i < self.altura and 0 <= j < self.largura

    def limpar_visitas(self):
        self.visitas_mundo = []
        self._chaves_visita = set()
        if self.pronto:
            self.mascara_visitada = np.zeros(self.grid.shape, dtype=np.uint8)
        else:
            self.mascara_visitada = None

    def limpar_historico(self):
        self.fronteiras_memoria = []
        self._fronteiras_cache_grid = -1
        self.limpar_visitas()

    def registrar_visita(self, x, y):
        if not self.pronto:
            return
        passo = self.passo_amostra_visita
        chave = (int(np.floor(x / passo)), int(np.floor(y / passo)))
        if chave in self._chaves_visita:
            return
        self._chaves_visita.add(chave)
        ponto = ((chave[0] + 0.5) * passo, (chave[1] + 0.5) * passo)
        self.visitas_mundo.append(ponto)
        self._marcar_visita(ponto)

    def _marcar_visita(self, ponto):
        if self.mascara_visitada is None:
            self.mascara_visitada = np.zeros(self.grid.shape, dtype=np.uint8)
        i, j = self.mundo_para_celula(*ponto)
        if not self.dentro(i, j):
            return
        raio_px = max(1, int(np.ceil(self.raio_visita / self.res)))
        cv2.circle(self.mascara_visitada, (j, i), raio_px, 1, -1)

    def _reconstruir_mascara_visitas(self):
        self.mascara_visitada = np.zeros(self.grid.shape, dtype=np.uint8)
        for ponto in self.visitas_mundo:
            self._marcar_visita(ponto)

    def celula_navegavel_proxima(self, i, j, raio=0.4):
        if self.dentro(i, j) and self.navegavel[i, j]:
            return i, j
        r = int(raio / self.res)
        i0, i1 = max(0, i - r), min(self.altura, i + r + 1)
        j0, j1 = max(0, j - r), min(self.largura, j + r + 1)
        candidatos = np.argwhere(self.navegavel[i0:i1, j0:j1])
        if len(candidatos) == 0:
            return None
        candidatos = candidatos + [i0, j0]
        d = (candidatos[:, 0] - i) ** 2 + (candidatos[:, 1] - j) ** 2
        melhor = candidatos[np.argmin(d)]
        return int(melhor[0]), int(melhor[1])

    def dijkstra(self, inicio, mascara_permitida=None,
                 mascara_penalidade=None, penalidade_adicional=0.0):
        nav_mapa = self.navegavel.copy()
        if mascara_permitida is not None:
            mascara_permitida = np.asarray(mascara_permitida, dtype=bool)
            if mascara_permitida.shape != nav_mapa.shape:
                raise ValueError('mascara_permitida deve ter o mesmo formato do mapa')
            nav_mapa &= mascara_permitida
        nav = nav_mapa.tolist()
        custo_mapa = self.custo.copy()
        if self.mascara_visitada is not None:
            custo_mapa[self.mascara_visitada > 0] += self.penalidade_visita
        if mascara_penalidade is not None and penalidade_adicional > 0:
            mascara_penalidade = np.asarray(mascara_penalidade, dtype=bool)
            if mascara_penalidade.shape != nav_mapa.shape:
                raise ValueError('mascara_penalidade deve ter o mesmo formato do mapa')
            custo_mapa[mascara_penalidade] += float(penalidade_adicional)
        custo = custo_mapa.tolist()
        dist = [[np.inf] * self.largura for _ in range(self.altura)]
        pai = {}
        i0, j0 = inicio
        if not self.dentro(i0, j0) or not nav[i0][j0]:
            self.dist = np.array(dist)
            self.pai = pai
            self.inicio = inicio
            return False
        dist[i0][j0] = 0.0
        fila = [(0.0, i0, j0)]
        while fila:
            d, i, j = heapq.heappop(fila)
            if d > dist[i][j]:
                continue
            for di, dj, passo in self.vizinhos:
                ni, nj = i + di, j + dj
                if not (0 <= ni < self.altura and 0 <= nj < self.largura):
                    continue
                if not nav[ni][nj]:
                    continue
                nd = d + passo * custo[ni][nj]
                if nd < dist[ni][nj]:
                    dist[ni][nj] = nd
                    pai[(ni, nj)] = (i, j)
                    heapq.heappush(fila, (nd, ni, nj))
        self.dist = np.array(dist)
        self.pai = pai
        self.inicio = inicio
        return True

    # ==================================================================
    # QUINAS EM L
    # ==================================================================
    def _shift(self, mask, di, dj):
        """Desloca mask em (di, dj) células (bordas viram 0)."""
        H, W = mask.shape
        out = np.zeros_like(mask)
        src_i0 = max(0, -di)
        src_i1 = H - max(0, di)
        dst_i0 = max(0, di)
        dst_i1 = H - max(0, -di)
        src_j0 = max(0, -dj)
        src_j1 = W - max(0, dj)
        dst_j0 = max(0, dj)
        dst_j1 = W - max(0, -dj)
        out[dst_i0:dst_i1, dst_j0:dst_j1] = mask[src_i0:src_i1, src_j0:src_j1]
        return out

    def detectar_quinas(self, dist_min_parede=0.15, dist_max_parede=0.8,
                        dist_min_robo=0.15, raio_cluster=0.30,
                        quinas_varridas=None, raio_exclusao=None):
        """Encontra regiões navegáveis entre dois braços perpendiculares de parede.

        Cada ponto representa o centro navegável da região em L, não uma célula
        arbitrária do primeiro trecho encontrado pela varredura do grid.
        """
        if not self.pronto:
            return []

        if raio_exclusao is None:
            raio_exclusao = self.raio_exclusao_quina
        pontos_bloqueados = tuple(sorted(
            (round(float(x), 3), round(float(y), 3))
            for x, y in (quinas_varridas or [])))
        chave_cache = (self._grid_contador, dist_min_parede,
                       dist_max_parede, dist_min_robo, raio_cluster,
                       pontos_bloqueados, raio_exclusao)
        # O cache também depende das quinas já varridas: uma visita nova deve
        # remover imediatamente os candidatos próximos, mesmo sem mapa novo.
        if self._quinas_cache_key == chave_cache:
            return self._quinas_cache

        paredes = self.ocupado.astype(np.uint8)
        r_max = max(1, int(np.ceil(dist_max_parede / self.res)))

        def distancia_na_direcao(di, dj):
            distancia = np.full((self.altura, self.largura), np.inf,
                                dtype=np.float32)
            for passo in range(1, r_max + 1):
                # _shift usa o sentido oposto do deslocamento da fonte.
                parede = self._shift(paredes, -di * passo, -dj * passo) > 0
                primeira = parede & ~np.isfinite(distancia)
                distancia[primeira] = passo * self.res
            return distancia

        # A distância mais próxima evita combinar paredes distantes e sem
        # relação, o que acontecia ao apenas acumular OR por todo o raio.
        parede_N = distancia_na_direcao(1, 0)
        parede_S = distancia_na_direcao(-1, 0)
        parede_L = distancia_na_direcao(0, 1)
        parede_O = distancia_na_direcao(0, -1)

        def faixa_parede(distancia):
            return ((distancia >= dist_min_parede) &
                    (distancia <= dist_max_parede))

        norte = faixa_parede(parede_N)
        sul = faixa_parede(parede_S)
        leste = faixa_parede(parede_L)
        oeste = faixa_parede(parede_O)

        # Basta haver paredes em duas direções perpendiculares. Não exigimos
        # que os lados opostos estejam livres: em corredores estreitos, a
        # parede oposta também pode estar dentro do raio de busca.
        padroes_l = (
            (norte & leste) |
            (norte & oeste) |
            (sul & leste) |
            (sul & oeste)
        )
        quinas_mask = (self.navegavel &
                       (self.dist_parede > dist_min_robo) & padroes_l)

        if pontos_bloqueados and raio_exclusao > 0:
            quinas_mask = quinas_mask.astype(np.uint8)
            raio_px = max(1, int(np.ceil(raio_exclusao / self.res)))
            for x, y in pontos_bloqueados:
                i, j = self.mundo_para_celula(x, y)
                if self.dentro(i, j):
                    cv2.circle(quinas_mask, (j, i), raio_px, 0, -1)
            quinas_mask = quinas_mask.astype(bool)

        if not quinas_mask.any():
            self._quinas_cache = []
            self._quinas_versao_grid = self._grid_contador
            self._quinas_cache_key = chave_cache
            print('[DEBUG][quinas] candidatas=0; nenhuma região em L navegável')
            return []

        # Fecha pequenos intervalos devidos à discretização do mapa e agrupa
        # cada região em L. O ponto retornado é o centro do grupo de candidatos.
        raio_c = max(1, int(round(raio_cluster / self.res)))
        tamanho_kernel = 2 * raio_c + 1
        kernel = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE, (tamanho_kernel, tamanho_kernel))
        agrupadas = cv2.dilate(quinas_mask.astype(np.uint8), kernel)
        n, rotulos, stats, _ = cv2.connectedComponentsWithStats(
            agrupadas, connectivity=8)

        pontos = []
        coords_candidatas = np.argwhere(quinas_mask)
        grupos_candidatos = rotulos[
            coords_candidatas[:, 0], coords_candidatas[:, 1]]
        for k in range(1, n):
            if stats[k, cv2.CC_STAT_AREA] == 0:
                continue
            coords = coords_candidatas[grupos_candidatos == k]
            if len(coords) == 0:
                continue
            centroide = coords.mean(axis=0)
            # Escolhe a célula candidata mais próxima do centroide, para que o
            # robô navegue para o meio da região livre delimitada pelo L.
            idx = np.argmin(((coords - centroide) ** 2).sum(axis=1))
            i, j = int(coords[idx, 0]), int(coords[idx, 1])
            x, y = self.celula_para_mundo(i, j)
            if any((x - qx) ** 2 + (y - qy) ** 2 < raio_exclusao ** 2
                   for qx, qy in pontos_bloqueados):
                continue
            pontos.append((x, y))

        self._quinas_cache = pontos
        self._quinas_versao_grid = self._grid_contador
        self._quinas_cache_key = chave_cache
        print(f'[DEBUG][quinas] candidatas={int(quinas_mask.sum())} '
              f'grupos={n - 1} centros={len(pontos)}')
        return pontos

    def quinas_nao_varridas(self, quinas_varridas, raio_exclusao=None):
        if raio_exclusao is None:
            raio_exclusao = self.raio_exclusao_quina
        todas = self.detectar_quinas(
            quinas_varridas=quinas_varridas, raio_exclusao=raio_exclusao)
        if not todas:
            return []
        r2 = raio_exclusao * raio_exclusao
        pendentes = []
        for (x, y) in todas:
            ja = False
            for (qx, qy) in quinas_varridas:
                if (x - qx) ** 2 + (y - qy) ** 2 < r2:
                    ja = True
                    break
            if not ja:
                pendentes.append((x, y))
        return pendentes

    def escolher_quina_para_varrer(self, quinas_varridas, proibidos, raio_ban,
                                    dist_max=None, raio_maximo=None, centro=None,
                                    raio_exclusao=None, partida=None,
                                    yaw_partida=0.0, margem_atras=0.0,
                                    limite_esquerda=None, frente_proibida=0.0,
                                    fim=None, raio_fim=0.5):
        """Retorna célula da quina mais próxima por caminho ainda não varrida."""
        pendentes = self.quinas_nao_varridas(quinas_varridas, raio_exclusao)
        if not pendentes:
            return None

        area_permitida = self.mascara_area_exploracao(
            partida, yaw_partida, margem_atras, limite_esquerda,
            frente_proibida, fim, raio_fim)
        self._mascara_params = (partida, yaw_partida, margem_atras,
                                limite_esquerda, frente_proibida, fim, raio_fim)

        melhor = None
        desc = {'inacessivel': 0, 'fora_limites': 0, 'proibida': 0, 'dist_max': 0,
                'raio_max': 0, 'ok': 0}

        for (x, y) in pendentes:
            i, j = self.mundo_para_celula(x, y)
            if not self.dentro(i, j):
                continue
            c = self.celula_navegavel_proxima(i, j, raio=0.5)
            if c is None:
                desc['inacessivel'] += 1
                continue
            ci, cj = c
            if not np.isfinite(self.dist[ci, cj]):
                desc['inacessivel'] += 1
                continue
            if not area_permitida[ci, cj]:
                desc['fora_limites'] += 1
                continue
            dist = self.dist[ci, cj] * self.res
            if dist_max is not None and dist > dist_max:
                desc['dist_max'] += 1
                continue
            cx, cy = self.celula_para_mundo(ci, cj)
            if centro is not None and raio_maximo is not None:
                if np.hypot(cx - centro[0], cy - centro[1]) > raio_maximo:
                    desc['raio_max'] += 1
                    continue
            if any(max(abs(cx - px), abs(cy - py)) < raio_ban for px, py in proibidos):
                desc['proibida'] += 1
                continue
            desc['ok'] += 1
            if melhor is None or dist < melhor[0]:
                melhor = (dist, ci, cj)

        print(f'[DEBUG][quina] pendentes={len(pendentes)} filtros={desc}')
        return None if melhor is None else (melhor[1], melhor[2])

    # ==================================================================
    # ÁREA ESTIMADA (bounding box)
    # ==================================================================
    def _calcular_area_estimada(self, margem=0.5):
        conhecidas = self.livre | self.ocupado | self.incerto
        if not conhecidas.any():
            return None
        ii, jj = np.where(conhecidas)
        x0 = jj.min() * self.res - margem
        x1 = (jj.max() + 1) * self.res + margem
        y0 = ii.min() * self.res - margem
        y1 = (ii.max() + 1) * self.res + margem
        c = np.cos(self.origem_yaw)
        s = np.sin(self.origem_yaw)
        cantos = [(self.ox + c * x - s * y,
                   self.oy + s * x + c * y)
                  for x, y in ((x0, y0), (x0, y1), (x1, y0), (x1, y1))]
        xs, ys = zip(*cantos)
        return (min(xs), max(xs), min(ys), max(ys))

    def get_area_estimada(self):
        return self._area_estimada

    def _fronteiras_dentro_area(self, area, margem_borda=0.05):
        if area is None:
            return None
        x_min, x_max, y_min, y_max = area
        cantos = [self.mundo_para_celula(x, y) for x, y in
                  ((x_min + margem_borda, y_min + margem_borda),
                   (x_min + margem_borda, y_max - margem_borda),
                   (x_max - margem_borda, y_min + margem_borda),
                   (x_max - margem_borda, y_max - margem_borda))]
        ii, jj = zip(*cantos)
        i_min, i_max = min(ii), max(ii)
        j_min, j_max = min(jj), max(jj)
        j_min = max(0, j_min); j_max = min(self.largura - 1, j_max)
        i_min = max(0, i_min); i_max = min(self.altura - 1, i_max)
        if i_max <= i_min or j_max <= j_min:
            return None

        sub_desc = self.nao_explorado_significativo[
            i_min:i_max + 1, j_min:j_max + 1]
        if not sub_desc.any():
            return None
        sub_livre = self.livre[i_min:i_max + 1, j_min:j_max + 1]
        perto_desc = cv2.dilate(sub_desc.astype(np.uint8),
                                np.ones((3, 3), np.uint8)) > 0
        sub_fronteira = sub_livre & perto_desc
        sub_fronteira = self._filtrar_componentes_pequenos(
            sub_fronteira, self.area_minima_fronteira)
        coords = np.argwhere(sub_fronteira)
        if len(coords) == 0:
            return None
        coords += [i_min, j_min]
        return coords

    def escolher_alvo_cobertura(self, proibidos, raio_proibido, centro=None,
                                 raio_maximo=None, dist_maxima_caminho=None,
                                 pos_robo=None, yaw_robo=0.0,
                                 partida=None, yaw_partida=0.0,
                                 margem_atras=0.0, limite_esquerda=None,
                                 frente_proibida=0.0, fim=None, raio_fim=0.5):
        area = self._area_estimada
        if area is None:
            return None
        coords = self._fronteiras_dentro_area(area)
        if coords is None or len(coords) == 0:
            return None

        area_permitida = None
        if partida is not None:
            area_permitida = self.mascara_area_exploracao(
                partida, yaw_partida, margem_atras, limite_esquerda,
                frente_proibida, fim, raio_fim)
            self._mascara_params = (partida, yaw_partida, margem_atras,
                                    limite_esquerda, frente_proibida, fim, raio_fim)

        melhor = None
        desc = {'inacessivel': 0, 'fora_area': 0, 'proibido': 0,
                'caminho_longe': 0, 'ok': 0}

        for (i, j) in coords:
            i, j = int(i), int(j)
            if not self.dentro(i, j):
                continue
            if not np.isfinite(self.dist[i, j]):
                desc['inacessivel'] += 1
                continue
            if area_permitida is not None and not area_permitida[i, j]:
                desc['fora_area'] += 1
                continue
            x, y = self.celula_para_mundo(i, j)
            if any(max(abs(x - px), abs(y - py)) < self.raio_ban
                   for px, py in proibidos):
                desc['proibido'] += 1
                continue
            if centro is not None and raio_maximo is not None:
                if np.hypot(x - centro[0], y - centro[1]) > raio_maximo:
                    continue
            dist_caminho = self.dist[i, j] * self.res
            if dist_maxima_caminho is not None and dist_caminho > dist_maxima_caminho:
                desc['caminho_longe'] += 1
                continue
            desc['ok'] += 1
            if melhor is None or dist_caminho < melhor[0]:
                melhor = (dist_caminho, i, j)

        area_str = (f'[{area[0]:.1f},{area[1]:.1f}]x[{area[2]:.1f},{area[3]:.1f}]'
                    if area else 'None')
        print(f'[DEBUG][cobertura] area={area_str} alvos={len(coords)} filtros={desc}')
        if melhor is None:
            return None
        return melhor[1], melhor[2]

    def mascara_area_exploracao(self, partida, yaw_partida,
                                 margem_atras=0.0, limite_esquerda=None,
                                 frente_proibida=0.0, fim=None, raio_fim=0.5):
        if margem_atras is None:
            margem_atras = 0.0
        if limite_esquerda is not None and limite_esquerda < 0:
            limite_esquerda = None
        if partida is None:
            return np.ones((self.altura, self.largura), dtype=bool)

        x_local = (np.arange(self.largura) + 0.5) * self.res
        y_local = (np.arange(self.altura) + 0.5) * self.res
        xx_local, yy_local = np.meshgrid(x_local, y_local)
        c = np.cos(self.origem_yaw)
        s = np.sin(self.origem_yaw)
        xx = self.ox + c * xx_local - s * yy_local
        yy = self.oy + s * xx_local + c * yy_local
        dx = xx - partida[0]
        dy = yy - partida[1]
        f = dx * np.cos(yaw_partida) + dy * np.sin(yaw_partida)
        l = -dx * np.sin(yaw_partida) + dy * np.cos(yaw_partida)
        f_min = max(-margem_atras, frente_proibida)
        permitida = f >= f_min
        if limite_esquerda is not None:
            permitida &= (l <= limite_esquerda)

        return permitida

    def fronteiras(self):
        if self._fronteiras_cache_grid == self._grid_contador:
            return self._fronteiras_cache

        desc_mask = self.desconhecido_significativo.astype(np.uint8)
        passavel = (self.livre | self.incerto_significativo).astype(np.uint8)
        perto = desc_mask.copy()
        for _ in range(3):
            perto = cv2.dilate(perto, np.ones((3, 3), np.uint8)) & passavel
        fronteira = (self.livre & (perto > 0)).astype(np.uint8)

        total = int(fronteira.sum())
        n, rotulos, stats, _ = cv2.connectedComponentsWithStats(fronteira, connectivity=8)
        grupos = []
        pequenos = 0
        area_minima_celulas = max(
            self.tamanho_minimo_fronteira,
            int(np.ceil(self.area_minima_fronteira / (self.res ** 2))))
        for k in range(1, n):
            if stats[k, cv2.CC_STAT_AREA] < area_minima_celulas:
                pequenos += 1
                continue
            grupos.append(np.argwhere(rotulos == k))
        for celulas in grupos:
            center = celulas.mean(axis=0).astype(int)
            cx, cy = self.celula_para_mundo(int(center[0]), int(center[1]))
            ja_existe = any(abs(cx - mx) < 0.3 and abs(cy - my) < 0.3
                            for mx, my in self.fronteiras_memoria)
            if not ja_existe:
                self.fronteiras_memoria.append((cx, cy))
        if len(self.fronteiras_memoria) > 300:
            self.fronteiras_memoria = self.fronteiras_memoria[-150:]

        self._fronteiras_cache = grupos
        self._fronteiras_cache_grid = self._grid_contador
        print(f'[DEBUG][fronteiras] livre={int(self.livre.sum())} '
              f'desc={int(self.desconhecido_significativo.sum())}/'
              f'{int(self.desconhecido.sum())} '
              f'incerto={int(self.incerto_significativo.sum())}/'
              f'{int(self.incerto.sum())} fronteira={total} comp={n-1} '
              f'min_comp={area_minima_celulas} filtrados={pequenos} '
              f'grupos_ok={len(grupos)} mem={len(self.fronteiras_memoria)}')
        return grupos

    def escolher_fronteira(self, proibidos, raio_proibido, centro=None, raio_maximo=None,
                           semiplano=None, dist_maxima_caminho=None,
                           pos_robo=None, yaw_robo=0.0,
                           partida=None, yaw_partida=0.0,
                           margem_atras=0.0, limite_esquerda=None,
                           frente_proibida=0.0, fim=None, raio_fim=0.5):
        melhor = None
        self.grupos = self.fronteiras()
        area_permitida = None
        if partida is not None:
            area_permitida = self.mascara_area_exploracao(
                partida, yaw_partida, margem_atras, limite_esquerda,
                frente_proibida, fim, raio_fim)
            self._mascara_params = (partida, yaw_partida, margem_atras,
                                    limite_esquerda, frente_proibida, fim, raio_fim)

        desc = {'inacessivel': 0, 'fora_area': 0, 'proibido': 0, 'semiplano': 0,
                'raio_max': 0, 'caminho_longe': 0, 'ok': 0}

        for celulas in self.grupos:
            d = self.dist[celulas[:, 0], celulas[:, 1]]
            alcancaveis = celulas[np.isfinite(d)]
            if len(alcancaveis) == 0:
                centro_grupo = celulas.mean(axis=0).astype(int)
                c = self.celula_navegavel_proxima(int(centro_grupo[0]),
                                                   int(centro_grupo[1]))
                if c is None or not np.isfinite(self.dist[c]):
                    desc['inacessivel'] += 1
                    continue
                alcancaveis = np.array([c])
            media = celulas.mean(axis=0)
            k = np.argmin(((alcancaveis - media) ** 2).sum(axis=1))
            i, j = int(alcancaveis[k][0]), int(alcancaveis[k][1])
            x, y = self.celula_para_mundo(i, j)

            if area_permitida is not None and not area_permitida[i, j]:
                desc['fora_area'] += 1
                continue
            if any(max(abs(x - px), abs(y - py)) < self.raio_ban for px, py in proibidos):
                desc['proibido'] += 1
                continue
            if semiplano is not None:
                sx, sy, syaw, margem = semiplano
                if (x - sx) * np.cos(syaw) + (y - sy) * np.sin(syaw) < -margem:
                    desc['semiplano'] += 1
                    continue
            if raio_maximo is not None and centro is not None:
                if np.hypot(x - centro[0], y - centro[1]) > raio_maximo:
                    desc['raio_max'] += 1
                    continue
            if dist_maxima_caminho is not None:
                if self.dist[i, j] * self.res > dist_maxima_caminho:
                    desc['caminho_longe'] += 1
                    continue

            custo_direcao = 0.0
            if pos_robo is not None:
                dx = x - pos_robo[0]
                dy = y - pos_robo[1]
                dn = np.hypot(dx, dy) + 1e-9
                cos_theta = (dx * np.cos(yaw_robo) + dy * np.sin(yaw_robo)) / dn
                custo_direcao = self.penalidade_volta * max(0.0, -cos_theta)

            desc['ok'] += 1
            nota = (self.dist[i, j] * self.res
                    + custo_direcao
                    - self.peso_tamanho * min(len(celulas), self.tamanho_maximo_bonus))
            if melhor is None or nota < melhor[0]:
                melhor = (nota, i, j)

        if melhor is None and self.fronteiras_memoria:
            print('[DEBUG][escolher] nenhuma ativa → tentando MEMÓRIA')
            desc_mem = {'inacessivel': 0, 'proibido': 0, 'explorada': 0, 'ok': 0}
            for mx, my in self.fronteiras_memoria:
                i, j = self.mundo_para_celula(mx, my)
                if not self.dentro(i, j):
                    continue
                janela = self.nao_explorado_significativo[
                    max(0, i - 3):i + 4, max(0, j - 3):j + 4]
                if not janela.any():
                    desc_mem['explorada'] += 1
                    continue
                c = self.celula_navegavel_proxima(i, j, raio=0.5)
                if c is None or not np.isfinite(self.dist[c]):
                    desc_mem['inacessivel'] += 1
                    continue
                ci, cj = c
                cx, cy = self.celula_para_mundo(ci, cj)
                if any(max(abs(cx - px), abs(cy - py)) < self.raio_ban
                       for px, py in proibidos):
                    desc_mem['proibido'] += 1
                    continue
                desc_mem['ok'] += 1
                nota = self.dist[ci, cj] * self.res
                if melhor is None or nota < melhor[0]:
                    melhor = (nota, ci, cj)
            print(f'[DEBUG][escolher] memória: {desc_mem}')

        print(f'[DEBUG][escolher] filtros: {desc}')
        if melhor is None:
            return None
        return melhor[1], melhor[2]

    def caminho_ate(self, alvo, espacamento=0.10):
        if not np.isfinite(self.dist[alvo]):
            return None
        celulas = [alvo]
        while celulas[-1] != self.inicio:
            if celulas[-1] not in self.pai:
                print(f'[DEBUG][caminho_ate] cadeia quebrada em {celulas[-1]}, alvo={alvo}')
                return None
            celulas.append(self.pai[celulas[-1]])
        celulas.reverse()
        passo = max(1, int(espacamento / self.res))
        escolhidas = celulas[passo::passo]
        if len(escolhidas) == 0 or escolhidas[-1] != celulas[-1]:
            escolhidas.append(celulas[-1])
        return [self.celula_para_mundo(i, j) for i, j in escolhidas]

    def desenhar(self, x_robo=None, y_robo=None, caminho=None, alvo=None,
                 fim=None, escala=3, quinas_vis=None, quadrados_vis=None):
        img = np.full((self.altura, self.largura, 3), 128, np.uint8)
        img[self.livre] = (255, 255, 255)
        img[self.livre & ~self.navegavel] = (200, 200, 255)
        img[self.incerto] = (180, 180, 180)
        img[self.ocupado] = (0, 0, 0)

        area_permitida_vis = None
        if self._mascara_params is not None:
            (partida_p, yaw_p, margem_p, limite_p,
             frente_p, fim_p, raio_fim_p) = self._mascara_params
            area_perm = self.mascara_area_exploracao(
                partida_p, yaw_p, margem_p, limite_p,
                frente_p, fim_p, raio_fim_p)
            if area_perm is not None and area_perm.shape == self.ocupado.shape:
                area_permitida_vis = area_perm & (self.livre | self.incerto)
                area_proibida = (~area_perm) & (~self.ocupado)
                img[area_proibida] = (70, 70, 180)

        for celulas in getattr(self, 'grupos', []):
            img[celulas[:, 0], celulas[:, 1]] = (255, 150, 0)

        for mx, my in self.fronteiras_memoria:
            i, j = self.mundo_para_celula(mx, my)
            if self.dentro(i, j):
                img[i, j] = (255, 255, 0)

        img = cv2.resize(img, (self.largura * escala, self.altura * escala),
                         interpolation=cv2.INTER_NEAREST)
        if area_permitida_vis is not None:
            area_permitida_vis = cv2.resize(
                area_permitida_vis.astype(np.uint8),
                (self.largura * escala, self.altura * escala),
                interpolation=cv2.INTER_NEAREST).astype(bool)

        def px(x, y):
            i, j = self.mundo_para_celula(x, y)
            return int((j + 0.5) * escala), int((i + 0.5) * escala)

        if self._area_estimada is not None:
            ax0, ax1, ay0, ay1 = self._area_estimada
            corners = [px(ax0, ay0), px(ax0, ay1),
                       px(ax1, ay1), px(ax1, ay0)]
            segmentos = list(zip(corners, corners[1:] + corners[:1]))
            for (x_a, y_a), (x_b, y_b) in segmentos:
                comp = int(np.hypot(x_b - x_a, y_b - y_a))
                for k in range(0, comp, 8):
                    f0 = k / max(comp, 1)
                    f1 = min(1.0, (k + 4) / max(comp, 1))
                    xa = int(x_a + (x_b - x_a) * f0)
                    ya = int(y_a + (y_b - y_a) * f0)
                    xb = int(x_a + (x_b - x_a) * f1)
                    yb = int(y_a + (y_b - y_a) * f1)
                    cv2.line(img, (xa, ya), (xb, yb), (0, 200, 0), 2)

        if caminho:
            pontos = ([px(x_robo, y_robo)] if x_robo is not None else []) + \
                     [px(x, y) for x, y in caminho]
            for a, b in zip(pontos[:-1], pontos[1:]):
                cv2.line(img, a, b, (0, 180, 0), 2)
        if alvo is not None:
            cv2.circle(img, px(*alvo), 6, (255, 0, 255), -1)
        if fim is not None:
            cv2.circle(img, px(*fim), 10, (0, 200, 0), 2)
            cv2.circle(img, px(*fim), 3, (0, 200, 0), -1)

        # quinas: amarelo = pendente, cinza-escuro = já varrida
        for (qx, qy, ja_varrida) in (quinas_vis or []):
            cor = (100, 100, 100) if ja_varrida else (0, 255, 255)
            cv2.circle(img, px(qx, qy), 5, cor, -1)
            cv2.circle(img, px(qx, qy), 9, cor, 1)

        for qx, qy, lado, yaw, estado in (quadrados_vis or []):
            c = np.cos(yaw)
            s = np.sin(yaw)
            meia = lado / 2.0
            vertices = []
            for f, l in ((-meia, -meia), (-meia, meia),
                         (meia, meia), (meia, -meia)):
                vertices.append(px(qx + f * c - l * s,
                                   qy + f * s + l * c))
            poligono = np.asarray(vertices, dtype=np.int32).reshape((-1, 1, 2))
            if estado == 'visitado':
                cor = np.asarray((60, 180, 60), dtype=np.float32)
                mascara_quadrado = np.zeros(img.shape[:2], dtype=np.uint8)
                cv2.fillPoly(mascara_quadrado, [poligono], 1)
                dentro = mascara_quadrado.astype(bool)
                if area_permitida_vis is not None:
                    dentro &= area_permitida_vis
                img[dentro] = (0.65 * img[dentro].astype(np.float32) +
                               0.35 * cor).astype(np.uint8)
                cv2.polylines(img, [poligono], True, (60, 180, 60), 2)
            else:
                cv2.polylines(img, [poligono], True, (0, 180, 255), 1)

        if x_robo is not None:
            cv2.circle(img, px(x_robo, y_robo), 5, (0, 0, 255), -1)
        for ppx, ppy in getattr(self, 'proibidos_vis', []):
            ci, cj = self.mundo_para_celula(ppx, ppy)
            if self.dentro(ci, cj):
                center = (int((cj + 0.5) * escala), int((ci + 0.5) * escala))
                cv2.circle(img, center, 4, (0, 0, 255), 1)
        return cv2.flip(img, 0)