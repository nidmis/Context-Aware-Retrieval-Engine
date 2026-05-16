from pathlib import Path

class DocumentLoader:

    def load_documents(self, data_path):
        documents = []
        for file_path in Path(data_path).rglob('*.txt'):
            with open(file_path, 'r', encoding='utf-8') as f:
                text = f.read()
            documents.append({'source': file_path.name, 'category': file_path.parent.name, 'content': text})
        return documents
