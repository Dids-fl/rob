from std_msgs.msg import Float64


class Garra():
    """Mixin de controle da garra (não bloqueante).

    Cada `controla_garra(cmd)` enfileira o comando; um timer interno
    publica um comando a cada `delay` segundos, sem travar o executor.
    Isso preserva a ordem/ritmo da garra física sem bloquear callbacks
    (imagem, laser, tags, controle de navegação).

    Uso:
        class MeuNo(Node, Garra):
            def __init__(self):
                super().__init__('meu_no')
                Garra.__init__(self, delay=1.0)
    """

    def __init__(self, delay: float = 1.0):
        self.delay = float(delay)

        self.ombro_pub = self.create_publisher(
            Float64,
            "/joint1_position_controller/command",
            10
        )
        self.garra_pub = self.create_publisher(
            Float64,
            "/joint2_position_controller/command",
            10
        )

        # Fila de comandos (publisher, valor) e controle de tempo.
        # O timer roda a ~20 Hz; internamente respeita `delay` entre
        # publicações para não saturar o controlador dos joints.
        self._garra_fila = []
        self._garra_ultimo_envio = 0.0
        self._garra_timer = self.create_timer(0.05, self._processar_garra)

    # ------------------------------------------------------------------
    # API pública
    # ------------------------------------------------------------------
    def controla_garra(self, command: str):
        """Enfileira um comando de garra. Não bloqueia o executor."""
        publisher, valor = self._resolver_comando(command)
        self._garra_fila.append((publisher, valor))

    def garra_ocupada(self) -> bool:
        """True se ainda há comandos de garra para publicar."""
        return len(self._garra_fila) > 0

    def limpar_garra(self):
        """Descarta comandos pendentes (usado no reset)."""
        self._garra_fila = []
        self._garra_ultimo_envio = 0.0

    # ------------------------------------------------------------------
    # Internos
    # ------------------------------------------------------------------
    def _resolver_comando(self, command: str):
        if command == 'abrir':
            return self.garra_pub, -1.0
        if command == 'fechar':
            return self.garra_pub, 0.0
        if command == 'cima':
            return self.ombro_pub, 1.5
        if command == 'frente':
            return self.ombro_pub, 0.0
        if command == 'baixo':
            return self.ombro_pub, -1.0
        raise ValueError(f"Comando desconhecido para a garra: {command!r}")

    def _agora(self):
        try:
            return self.get_clock().now().nanoseconds / 1e9
        except Exception:
            return 0.0

    def _processar_garra(self):
        if not self._garra_fila:
            return
        agora = self._agora()
        # Primeiro comando publica imediatamente; seguintes respeitam delay.
        if self._garra_ultimo_envio > 0.0:
            if (agora - self._garra_ultimo_envio) < self.delay:
                return
        publisher, valor = self._garra_fila.pop(0)
        msg = Float64()
        msg.data = valor
        publisher.publish(msg)
        self._garra_ultimo_envio = agora