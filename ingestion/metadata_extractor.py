import re

class MetadataExtractor:
    TECH_PATTERNS = {'kubernetes': '\\b(?:kubernetes|k8s|kubectl|pod[s]?|deployment|replica|HPA|CrashLoopBackOff|OOMKilled|node)\\b', 'database': '\\b(?:PostgreSQL|MySQL|MongoDB|database|connection pool|read replica|replication lag|query)\\b', 'cache': '\\b(?:Redis|Memcached|cache|eviction|key expiration|cache hit)\\b', 'messaging': '\\b(?:Kafka|RabbitMQ|SQS|message queue|consumer|producer|lag|topic)\\b', 'ci_cd': '\\b(?:Jenkins|GitHub Actions|CI/CD|pipeline|deployment|rollback|blue.green|canary)\\b', 'monitoring': '\\b(?:Prometheus|Grafana|Datadog|alert|monitoring|metric|dashboard|SLA)\\b', 'networking': '\\b(?:load balancer|DNS|CDN|SSL|TLS|HTTP|timeout|latency|routing)\\b', 'auth': '\\b(?:OAuth|JWT|token|authentication|authorization|identity provider|SSO)\\b'}
    SEVERITY_KEYWORDS = {'critical': ['outage', 'down', 'crash', 'unavailable', 'data loss', 'security breach', 'production failure', 'CrashLoopBackOff'], 'high': ['timeout', 'high latency', 'slow', 'error rate', 'connection pool', 'memory saturation', 'OOMKilled'], 'medium': ['degraded', 'intermittent', 'delayed', 'cache eviction', 'lag', 'replication'], 'low': ['warning', 'informational', 'maintenance', 'best practice', 'guide', 'recommendation']}
    ERROR_CODE_PATTERN = re.compile('\\bHTTP\\s*(\\d{3})\\b', re.IGNORECASE)
    SERVICE_PATTERN = re.compile('\\b([a-z][\\w-]*(?:-service|-api|-worker|-gateway))\\b', re.IGNORECASE)

    def extract(self, text: str, category: str='') -> dict:
        text_lower = text.lower()
        return {'severity': self._detect_severity(text_lower), 'services': self._extract_services(text), 'technologies': self._extract_technologies(text), 'error_codes': self._extract_error_codes(text), 'doc_type': self._classify_doc_type(text_lower, category)}

    def _detect_severity(self, text: str) -> str:
        for level in ('critical', 'high', 'medium', 'low'):
            for kw in self.SEVERITY_KEYWORDS[level]:
                if kw.lower() in text:
                    return level
        return 'low'

    def _extract_services(self, text: str) -> list[str]:
        return list({m.group(0).lower() for m in self.SERVICE_PATTERN.finditer(text)})

    def _extract_technologies(self, text: str) -> list[str]:
        found = []
        for (tech, pattern) in self.TECH_PATTERNS.items():
            if re.search(pattern, text, re.IGNORECASE):
                found.append(tech)
        return found

    def _extract_error_codes(self, text: str) -> list[str]:
        return list({m.group(0) for m in self.ERROR_CODE_PATTERN.finditer(text)})

    def _classify_doc_type(self, text: str, category: str) -> str:
        if 'incident' in category:
            return 'incident_report'
        elif 'api_failure' in category or 'failure' in category:
            return 'api_failure_log'
        elif 'deployment' in category or 'deploy' in text:
            return 'deployment_guide'
        elif 'monitoring' in category or 'alert' in text:
            return 'monitoring_alert'
        elif 'scaling' in category or 'autoscal' in text:
            return 'scaling_doc'
        return 'general'
