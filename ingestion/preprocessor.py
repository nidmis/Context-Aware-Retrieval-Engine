import re

class Preprocessor:

    def clean_text(self, text):
        text = re.sub('\\s+', ' ', text)
        return text.strip()
