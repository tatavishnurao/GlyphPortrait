"""Start the web page on this computer only: python app.py (needs the 'demo' extra)."""

from glyphforge.app import build_app

if __name__ == "__main__":
    build_app().launch(server_name="127.0.0.1", share=False)
