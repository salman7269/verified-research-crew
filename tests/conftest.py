import pytest

from research_crew.config import Settings
from research_crew.sources.pubmed import SampleLibrary
from research_crew.tools import LiteratureToolset


@pytest.fixture
def library() -> SampleLibrary:
    return SampleLibrary()


@pytest.fixture
def articles(library: SampleLibrary):
    return library.articles


@pytest.fixture
def toolset(library: SampleLibrary) -> LiteratureToolset:
    return LiteratureToolset(library)


@pytest.fixture
def settings() -> Settings:
    return Settings(source="sample", llm_provider="offline", max_articles=5)
