
from flask import Flask

from app.routes import main


def create_app():
    app = Flask(__name__)

    app.config["JSON_SORT_KEYS"] = False
    app.config["SECRET_KEY"] = "experia-intelligence-development-key"

    app.register_blueprint(main)

    return app
