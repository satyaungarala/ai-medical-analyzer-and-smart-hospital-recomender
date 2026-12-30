"""
ASGI config for Predicting_Donor_Selection_and_Multi_Organ_Transplantation_within_Organ project.

It exposes the ASGI callable as a module-level variable named ``application``.

For more information on this file, see
https://docs.djangoproject.com/en/4.1/howto/deployment/asgi/
"""

import os

from django.core.asgi import get_asgi_application

os.environ.setdefault('DJANGO_SETTINGS_MODULE', 'Predicting_Donor_Selection_and_Multi_Organ_Transplantation_within_Organ.settings')

application = get_asgi_application()
