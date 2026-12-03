import rclpy
from rclpy.node import Node
from geometry_msgs.msg import Twist
import cv2

from projeto.explorar import Explorar
from projeto.seguidor_linha import SeguidorLinha
from projeto.visao import normalizar_id


class Projeto(Node):
    def __init__(self, id_alvo, cor_alvo, modo_fisico,
                 id_tag_secreta, id_tag_entrada, id_tag_saida,
                 id_tag_final='250'):
        super().__init__('projeto_node')

        self.id_alvo = normalizar_id(id_alvo)
        self.cor_alvo = cor_alvo
        self.modo_fisico = modo_fisico
        self.id_tag_secreta = normalizar_id(id_tag_secreta)
        self.id_tag_entrada = normalizar_id(id_tag_entrada)
        self.id_tag_saida = normalizar_id(id_tag_saida)
        # Tag onde o robô para na volta e solta o creeper.
        self.id_tag_final = normalizar_id(id_tag_final)

        self.linha_node = SeguidorLinha(tag_alvo_id=self.id_tag_entrada)
        self.explorar_node = Explorar(
            id_alvo=self.id_alvo,
            cor_alvo=self.cor_alvo,
            modo_fisico=self.modo_fisico,
            id_tag_secreta=self.id_tag_secreta,
            id_tag_saida=self.id_tag_saida)
        papeis_tags = {
            self.id_tag_entrada: 'entrada',
            self.id_tag_saida: 'saida',
            self.id_tag_secreta: 'secreta',
            self.id_tag_final: 'base',
            self.id_alvo: 'tag do creeper',
        }
        self.linha_node.avisos_tags.papeis = papeis_tags
        self.explorar_node.avisos_tags.papeis = papeis_tags
        self.explorar_node.raio_maximo = None

        self.robot_state = 'seguidor_ida'
        self.state_machine = {
            'seguidor_ida': self.seguidor_ida,
            'explorador': self.explorador,
            'seguidor_volta': self.seguidor_volta,
            'soltar_creeper': self.soltar_creeper,
            'done': self.done,
        }
        self.linha_ida_iniciada = False
        self.linha_volta_iniciada = False
        self.soltar_iniciado = False
        self.inicio_soltar = None
        self.fim_fila_soltar = None
        self.tempo_assentar_garra = 1.5   # s após o último comando da garra
        self.tempo_max_soltar = 15.0
        self.twist = Twist()
        self.cmd_vel_pub = self.create_publisher(Twist, 'cmd_vel', 10)
        self.timer = self.create_timer(0.05, self.control)

    def _spin_cliente(self, node):
        for _ in range(10):
            if not rclpy.ok():
                return
            rclpy.spin_once(node, timeout_sec=0.0)

    def seguidor_ida(self):
        if not self.linha_ida_iniciada:
            print('\nIniciando [SEGUE LINHA - IDA]...')
            self.linha_node.modo_retorno = False
            self.linha_node.tag_alvo_id = self.id_tag_entrada
            self.linha_node.reset()
            self.linha_ida_iniciada = True

        self._spin_cliente(self.linha_node)
        if self.linha_node.robot_state != 'done':
            return

        print(f'[SEGUE LINHA - IDA] Finalizada: {self.linha_node.resultado}')
        if self.linha_node.resultado == 'entrada_labirinto':
            self.robot_state = 'explorador'
        else:
            print('[PROJETO] A linha de ida terminou sem reconhecer a tag de entrada.')
            self.robot_state = 'done'

    def explorador(self):
        if self.explorar_node.robot_state == 'done' and \
                self.explorar_node.resultado is None:
            print(f'\nIniciando [EXPLORAR] creeper={self.id_alvo}/{self.cor_alvo}, '
                  f'tag secreta={self.id_tag_secreta}, '
                  f'tag saída={self.id_tag_saida}...')
            self.explorar_node.reset()
            return

        self._spin_cliente(self.explorar_node)
        if self.explorar_node.robot_state != 'done':
            return

        resultado = self.explorar_node.resultado
        print(f'[EXPLORAR] Finalizada: {resultado}')
        creeper_detectado = self.explorar_node.creeper_alvo or self.explorar_node.creeper
        if creeper_detectado is not None:
            print(f'Creeper id={creeper_detectado.get("id", "?")} cor={creeper_detectado.get("color", "?")} '
                  f'dist={creeper_detectado.get("distancia", -1):.2f}m')
        if self.explorar_node.tag_secreta_info is not None:
            print(f'Tag secreta lida: {self.explorar_node.tag_secreta_info}')

        creeper_ok = self.explorar_node.creeper_capturado
        secreta_ok = self.explorar_node.tag_secreta_lida

        if resultado == 'saida':
            # Achou a saída: continua para o segue-linha de volta mesmo que
            # o creeper não tenha sido capturado (apenas avisa).
            if not creeper_ok:
                print('[PROJETO] AVISO: creeper não foi capturado com sucesso; '
                      'continuando para a linha de volta mesmo assim.')
            if not secreta_ok:
                print('[PROJETO] AVISO: tag secreta não foi lida; continuando '
                      'para a linha de volta mesmo assim.')
            print('\nIniciando [SEGUE LINHA - VOLTA]...')
            self.linha_node.iniciar_retorno(self.id_tag_final)
            self.linha_volta_iniciada = True
            self.robot_state = 'seguidor_volta'
            return

        # Não achou a saída. Só aqui a missão é encerrada de verdade — a
        # exploração já tentou por conta própria (buscar_saida) e esgotou
        # tempo/fronteiras. Avisos sobre creeper/tag secreta já foram dados.
        if not creeper_ok:
            print('[PROJETO] AVISO: creeper não foi capturado com sucesso.')
        if not secreta_ok:
            print('[PROJETO] AVISO: tag secreta não foi lida.')
        print(f'[PROJETO] Missão encerrada: exploração terminou com '
              f'resultado="{resultado}" (saída não encontrada).')
        self.robot_state = 'done'

    def seguidor_volta(self):
        if not self.linha_volta_iniciada:
            self.linha_node.iniciar_retorno(self.id_tag_final)
            self.linha_volta_iniciada = True
        self._spin_cliente(self.linha_node)
        if self.linha_node.robot_state != 'done':
            return
        if self.linha_node.resultado == 'tag_inicial':
            print(f'[PROJETO] Tag final {self.id_tag_final} alcançada na '
                  'volta. Indo soltar o creeper.')
            self.robot_state = 'soltar_creeper'
        else:
            print(f'[PROJETO] Seguidor de volta terminou sem chegar à tag final: '
                  f'{self.linha_node.resultado}')
            self.robot_state = 'done'

    def soltar_creeper(self):
        """Robô parado perto da tag final: processo reverso da captura —
        abaixa a garra e abre para soltar o creeper."""
        self.twist = Twist()
        self.cmd_vel_pub.publish(self.twist)
        garra = self.explorar_node   # é ele que tem a garra (mixin Garra)
        agora = self.get_clock().now().nanoseconds / 1e9

        if not self.soltar_iniciado:
            print('\nIniciando [SOLTAR CREEPER]: abaixando e abrindo a garra...')
            self.soltar_iniciado = True
            self.inicio_soltar = agora
            self.fim_fila_soltar = None
            if self.modo_fisico:
                garra.controla_garra('frente')
                garra.controla_garra('frente')
                garra.controla_garra('abrir')
                garra.controla_garra('abrir')

        # O timer da garra só roda se o nó dela for "girado".
        self._spin_cliente(garra)

        if self.modo_fisico and garra.garra_ocupada():
            if agora - self.inicio_soltar < self.tempo_max_soltar:
                return
            print('[SOLTAR CREEPER] AVISO: timeout esperando a garra.')
        if self.fim_fila_soltar is None:
            self.fim_fila_soltar = agora
        # Dá tempo do último comando terminar de mover a garra.
        if self.modo_fisico and \
                agora - self.fim_fila_soltar < self.tempo_assentar_garra:
            return

        print('[SOLTAR CREEPER] Creeper solto. Missão concluída.')
        self.robot_state = 'done'

    def done(self):
        self.twist = Twist()

    def control(self):
        self.state_machine[self.robot_state]()
        if self.robot_state == 'done':
            self.cmd_vel_pub.publish(self.twist)


def ler_id(prompt):
    while True:
        valor = input(prompt).strip()
        if valor:
            return normalizar_id(valor)
        print('Informe um ID válido.')


def ler_configuracao():
    print('\n=== Missão: explorar, resgatar e retornar ===')
    id_alvo = ler_id('ID do creeper alvo (tag): ')
    cor_digitada = input('Cor (Vermelho/Azul/Verde): ').strip().lower()
    id_tag_secreta = ler_id('ID da tag secreta: ')
    id_tag_entrada = ler_id('ID da tag de entrada: ')
    id_tag_saida = ler_id('ID da tag de saída: ')
    tag_final_digitada = input('ID da tag final, onde soltar o creeper [250]: ').strip()
    id_tag_final = normalizar_id(tag_final_digitada) if tag_final_digitada else '250'
    resposta_robo_fisico = input('Robô físico? (s/n): ').strip().lower()

    nomes_de_cor = {'vermelho': 'Vermelho', 'red': 'Vermelho', 'r': 'Vermelho',
               'azul': 'Azul', 'blue': 'Azul', 'b': 'Azul',
               'verde': 'Verde', 'green': 'Verde', 'g': 'Verde'}
    cor_alvo = nomes_de_cor.get(cor_digitada, cor_digitada.capitalize())
    if cor_alvo not in ('Vermelho', 'Azul', 'Verde'):
        raise ValueError('Cor inválida. Use Vermelho, Azul ou Verde.')

    ids_tags = [id_alvo, id_tag_secreta, id_tag_entrada, id_tag_saida,
                id_tag_final]
    if len(set(ids_tags)) != len(ids_tags):
        raise ValueError('Os IDs do creeper e das quatro tags devem ser diferentes.')

    modo_fisico = resposta_robo_fisico in ('s', 'sim', 'y', 'yes', '1')
    print(f'  → Creeper: id={id_alvo} cor={cor_alvo}; '
          f'secreta={id_tag_secreta}; entrada={id_tag_entrada}; '
          f'saída={id_tag_saida}; final={id_tag_final}; '
          f'físico={modo_fisico}\n')

    return {
        'id_alvo': id_alvo,
        'cor_alvo': cor_alvo,
        'modo_fisico': modo_fisico,
        'id_tag_secreta': id_tag_secreta,
        'id_tag_entrada': id_tag_entrada,
        'id_tag_saida': id_tag_saida,
        'id_tag_final': id_tag_final,
    }


def main(args=None):
    configuracao = ler_configuracao()
    rclpy.init(args=args)
    no_missao = Projeto(**configuracao)
    try:
        while rclpy.ok() and no_missao.robot_state != 'done':
            rclpy.spin_once(no_missao, timeout_sec=0.1)
    except KeyboardInterrupt:
        print('\n[MAIN] Ctrl+C')
    finally:
        # Sempre imprime, independente de como a missão terminou
        # (sucesso, falha, Ctrl+C ou erro).
        try:
            texto = no_missao.explorar_node.posicao_tag_secreta_texto()
        except Exception as e:
            texto = f'Tag secreta não encontrada (erro ao ler: {e})'
        print('\n' + '=' * 60)
        print(f'[RESULTADO] {texto}')
        print('=' * 60 + '\n')
        if rclpy.ok():
            for node in (no_missao.linha_node, no_missao.explorar_node):
                try:
                    node.cmd_vel_pub.publish(Twist())
                    node.destroy_node()
                except Exception:
                    pass
            try:
                no_missao.cmd_vel_pub.publish(Twist())
            except Exception:
                pass
        try:
            no_missao.destroy_node()
        except Exception:
            pass
        if rclpy.ok():
            rclpy.shutdown()
        cv2.destroyAllWindows()


if __name__ == '__main__':
    main()
