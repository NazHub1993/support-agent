from langsmith import traceable

@traceable
def write_hello():
    return "Hello"

def test_write_hello_is_traced():
    result=write_hello()

    assert result == "Hello"