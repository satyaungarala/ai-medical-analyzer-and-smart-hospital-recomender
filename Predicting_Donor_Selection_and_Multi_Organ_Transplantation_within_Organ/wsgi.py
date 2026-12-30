"""
WSGI config for Predicting_Donor_Selection_and_Multi_Organ_Transplantation_within_Organ project.

It exposes the WSGI callable as a module-level variable named ``application``.

For more information on this file, see
https://docs.djangoproject.com/en/4.1/howto/deployment/wsgi/
"""

import os

from django.core.wsgi import get_wsgi_application

os.environ.setdefault('DJANGO_SETTINGS_MODULE', 'Predicting_Donor_Selection_and_Multi_Organ_Transplantation_within_Organ.settings')

application = get_wsgi_application()
