from django.urls import path

from .views import (
    CatalogView,
    GenerateView,
    GenerationRunView,
    GenerationStatusView,
    HomeView,
    OptionsView,
    ReaderView,
    SeedCatalogView,
    StoryExportView,
)

urlpatterns = [
    path("", HomeView.as_view(), name="home"),
    path("opzioni/", OptionsView.as_view(), name="options"),
    path("opzioni/categorie/", SeedCatalogView.as_view(), name="seed-catalog"),
    path("generazione/", GenerateView.as_view(), name="generate"),
    path("generazione/<slug:run_id>/", GenerationRunView.as_view(), name="generation-run"),
    path("generazione/<slug:run_id>/stato/", GenerationStatusView.as_view(), name="generation-status"),
    path("racconti/", CatalogView.as_view(), name="catalog"),
    path("racconti/esporta/", StoryExportView.as_view(), name="export-stories"),
    path("racconti/<slug:tree_id>/", ReaderView.as_view(), name="story"),
    path("racconti/<slug:tree_id>/trame/<path:node_id>/", ReaderView.as_view(), name="route"),
]
