import os
from pathlib import Path

# Build paths inside the project like this: BASE_DIR / 'subdir'.
BASE_DIR = Path(__file__).resolve().parent.parent

SECRET_KEY = 'django-insecure-dxenpz9(xheku#%mfz)8z)hf4%(jvt(54p9)3qf$0rsf@!_wf#'

DEBUG = True

ALLOWED_HOSTS = ['*']

INSTALLED_APPS = [
    'django.contrib.admin',
    'django.contrib.auth',
    'django.contrib.contenttypes',
    'django.contrib.sessions',
    'django.contrib.messages',
    'django.contrib.staticfiles',
    
    # Third party apps
    'rest_framework',
    
    # Project app
    'attendance.apps.AttendanceConfig',
]

MIDDLEWARE = [
    'django.middleware.security.SecurityMiddleware',
    'django.contrib.sessions.middleware.SessionMiddleware',
    'django.middleware.common.CommonMiddleware',
    'django.middleware.csrf.CsrfViewMiddleware',
    'django.contrib.auth.middleware.AuthenticationMiddleware',
    'django.contrib.messages.middleware.MessageMiddleware',
    'django.middleware.clickjacking.XFrameOptionsMiddleware',
]

ROOT_URLCONF = 'smart_attendance.urls'

TEMPLATES = [
    {
        'BACKEND': 'django.template.backends.django.DjangoTemplates',
        'DIRS': [BASE_DIR / 'templates'],
        'APP_DIRS': True,
        'OPTIONS': {
            'context_processors': [
                'django.template.context_processors.debug',
                'django.template.context_processors.request',
                'django.contrib.auth.context_processors.auth',
                'django.contrib.messages.context_processors.messages',
                'django.template.context_processors.media',
            ],
        },
    },
]

WSGI_APPLICATION = 'smart_attendance.wsgi.application'

DATABASES = {
    'default': {
        'ENGINE': 'django.db.backends.sqlite3',
        'NAME': BASE_DIR / 'db.sqlite3',
    }
}

AUTH_PASSWORD_VALIDATORS = [
    {
        'NAME': 'django.contrib.auth.password_validation.UserAttributeSimilarityValidator',
    },
    {
        'NAME': 'django.contrib.auth.password_validation.MinimumLengthValidator',
    },
    {
        'NAME': 'django.contrib.auth.password_validation.CommonPasswordValidator',
    },
    {
        'NAME': 'django.contrib.auth.password_validation.NumericPasswordValidator',
    },
]

LANGUAGE_CODE = 'en-us'
TIME_ZONE = 'UTC'
USE_I18N = True
USE_TZ = True

# Static files
STATIC_URL = '/static/'
STATICFILES_DIRS = [BASE_DIR / 'static']
STATIC_ROOT = BASE_DIR / 'staticfiles'

# Media files (for student photos and checkpoint verification snapshots)
MEDIA_URL = '/media/'
MEDIA_ROOT = BASE_DIR / 'media'

DEFAULT_AUTO_FIELD = 'django.db.models.BigAutoField'

# REST Framework settings
REST_FRAMEWORK = {
    'DEFAULT_PERMISSION_CLASSES': [
        'rest_framework.permissions.AllowAny',
    ],
    'DEFAULT_RENDERER_CLASSES': [
        'rest_framework.renderers.JSONRenderer',
        'rest_framework.renderers.BrowsableAPIRenderer',
    ],
}

# Smart Attendance AI & Checkpoint Settings
AI_MODELS_DIR = BASE_DIR / 'models'
AUTO_START_SCHEDULER = False  # Keep False so camera captures only when explicitly triggered
MAX_CHECKPOINTS_PER_SESSION = 4
DEFAULT_CHECKPOINT_MINUTES = [25, 50, 65]
DEFAULT_BURST_DURATION_SECONDS = 5
DEFAULT_BURST_FPS = 2

# Face Recognition Matching & Margin Calibration (Configurable)
# Base cosine similarity threshold for SFace (typical range: 0.36 - 0.50, starting experiment at 0.45)
FACE_MATCH_SIMILARITY_THRESHOLD = 0.45

# Minimum margin required between best match and runner-up match to prevent ambiguous identity assignment.
# If (best_score - second_best_score) < margin, match is treated as AMBIGUOUS / UNVERIFIED.
FACE_MATCH_MARGIN_THRESHOLD = 0.08

# Multi-Image Face Enrollment Quality Verification Settings
# Rejects enrollment photos where the face is smaller than this width/height (pixels)
ENROLLMENT_MIN_FACE_SIZE = 40

# Rejects enrollment photos where the face is too blurry (Laplacian variance threshold)
# Standard sharp portraits typically score 100 - 500+; blurry faces fall below 35.0
ENROLLMENT_MIN_SHARPNESS = 35.0

