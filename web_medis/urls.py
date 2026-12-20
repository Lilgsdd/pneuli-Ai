from django.contrib import admin
from django.urls import path
from prediksi import views  
from django.conf import settings
from django.conf.urls.static import static

# PASTIKAN NIFNYA 'urlpatterns' (dengan 's' di belakang) dan berupa list []
urlpatterns = [
    path('admin/', admin.site.urls),
    path('', views.halaman_utama, name='halaman_utama'),
]

if settings.DEBUG:
    urlpatterns += static(settings.MEDIA_URL, document_root=settings.MEDIA_ROOT)