"""Sequential Flower message delivery for a single machine."""

from flwr.app import Context, RecordDict


def context(node, cfg):
    return Context(
        run_id=1,
        node_id=node,
        node_config={"id": node - 1},
        state=RecordDict(),
        run_config=cfg,
    )


class LocalGrid:
    def __init__(self, cfg, client_app, num_clients):
        self.client_app = client_app
        self.clients = {i: context(i, cfg) for i in range(1, num_clients + 1)}

    def get_node_ids(self):
        return self.clients.keys()

    def send_and_receive(self, messages):
        for msg in messages:
            yield self.client_app(msg, self.clients[msg.metadata.dst_node_id])
