import os
from pathlib import Path
from secrets import token_urlsafe

from narrative_generator.config import DEFAULT_DATA

SECRET_KEY = os.getenv("ATLAS_SECRET_KEY") or token_urlsafe(48)
DEBUG = os.getenv("ATLAS_DEBUG", "1") == "1"
ALLOWED_HOSTS = ["localhost", "127.0.0.1", "[::1]"]
ROOT_URLCONF = "narrative_generator.web.urls"
WSGI_APPLICATION = "narrative_generator.web.wsgi.application"
INSTALLED_APPS = ["django.contrib.staticfiles", "narrative_generator.web"]
MIDDLEWARE = [
    "django.middleware.security.SecurityMiddleware",
    "django.middleware.common.CommonMiddleware",
    "django.middleware.csrf.CsrfViewMiddleware",
    "django.middleware.clickjacking.XFrameOptionsMiddleware",
]
TEMPLATES = [{
    "BACKEND": "django.template.backends.django.DjangoTemplates",
    "APP_DIRS": True,
    "OPTIONS": {"context_processors": ["django.template.context_processors.request"]},
}]
STATIC_URL = "/static/"
LANGUAGE_CODE = "it"
TIME_ZONE = "Europe/Rome"
DATA_DIR = Path(os.getenv("ATLAS_DATA_DIR", DEFAULT_DATA))
