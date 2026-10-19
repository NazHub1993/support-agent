from pathlib import Path
from support_agent.parsers import parse_html

def test_parse_html_preserves_table_headers(tmp_path: Path):
    file_path = tmp_path / "refunds.html"
    file_path.write_text(
        """
        <html>
          <head><title>Refund Policy</title></head>
          <body>
            <h1>Refund Policy</h1>
            <table>
              <tr>
                <th>Customer tier</th>
                <th>Refund limit</th>
              </tr>
              <tr>
                <td>Standard</td>
                <td>$50</td>
              </tr>
              <tr>
                <td>Premium</td>
                <td>$200</td>
              </tr>
            </table>
          </body>
        </html>
        """,
        encoding="utf-8",
    )

    document = parse_html(file_path)

    assert "Customer tier: Standard" in document.text
    assert "Refund limit: $50" in document.text
    assert "Customer tier: Premium" in document.text
    assert "Refund limit: $200" in document.text
    assert document.metadata["title"] == "Refund Policy"
