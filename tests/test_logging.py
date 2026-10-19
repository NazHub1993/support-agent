import json
from support_agent.logging import configure_logging, get_logger

def test_prod_logs_json(make_settings, capsys):

    configure_logging(make_settings(environment="prod"))
    #I have created a logger event here
    get_logger("test").info("ticket_received",ticket_id="t1")




    last_line=capsys.readouterr().out.strip().splitlines()[-1]
    event=json.loads(last_line)





    #here I am checking whether I am getting the expected output
    assert event["event"] == "ticket_received"
    assert event["ticket_id"] == "t1"
    assert event["level"] == "info"

def test_debug_hidden_at_info_level(make_settings,capsys):
    configure_logging(make_settings(environment="prod",log_level="INFO"))

    get_logger("test").debug("noisy message")

    assert capsys.readouterr().out == ""
