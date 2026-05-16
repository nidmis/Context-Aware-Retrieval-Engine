from models.vertex_mock import GenerativeModel
import re

class IntentClassifier:

    def __init__(self, generative_model: GenerativeModel):
        self.model = generative_model

    def classify(self, query: str) -> dict:
        return self.model.classify_intent(query)

class QueryExpander:

    def __init__(self, generative_model: GenerativeModel):
        self.model = generative_model

    def expand_query(self, query: str) -> str:
        return self.model.expand_query(query)

class MultiQueryDecomposer:

    def __init__(self, generative_model: GenerativeModel):
        self.model = generative_model

    def decompose(self, query: str) -> list[str]:
        return self.model.decompose_query(query)

class QueryEntityExtractor:
    SERVICE_PATTERN = re.compile('\\b([a-z][\\w-]*(?:-service|-api|-worker|-gateway))\\b', re.IGNORECASE)
    ERROR_CODE_PATTERN = re.compile('\\bHTTP\\s*(\\d{3})\\b|\\b([45]\\d{2})\\b', re.IGNORECASE)

    def extract(self, query: str) -> dict:
        services = list({m.group(0).lower() for m in self.SERVICE_PATTERN.finditer(query)})
        codes = list({m.group(0) for m in self.ERROR_CODE_PATTERN.finditer(query)})
        return {'services': services, 'error_codes': codes}
