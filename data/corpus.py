"""Technical corpus — 15 paragraphs with intentional semantic overlap.

Each entry: {"chunk_id": str, "text": str}
NO topic field. Topic mapping lives in debug_only/topic_map.json.
"""

CORPUS = [
    {
        "chunk_id": "chunk_autoscaling",
        "text": (
            "The platform employs horizontal pod autoscaling (HPA) to dynamically "
            "adjust compute resources during traffic spikes. When CPU utilization "
            "exceeds 70% or request latency surpasses the 200ms SLA threshold, the "
            "autoscaler provisions additional replicas within 30 seconds. Burst "
            "absorption is handled through a combination of pre-warmed instance pools "
            "and predictive scaling based on historical traffic patterns. The system "
            "can scale from 3 to 150 pods across multiple availability zones, ensuring "
            "that peak load periods such as flash sales or viral events are handled "
            "without service degradation."
        ),
    },
    {
        "chunk_id": "chunk_load_balancing",
        "text": (
            "Traffic distribution across service instances is managed by a Layer 7 "
            "load balancer with weighted round-robin and least-connections algorithms. "
            "The balancer performs health checks every 5 seconds and removes unhealthy "
            "instances from the rotation within 15 seconds. Under high concurrency "
            "scenarios exceeding 10,000 requests per second, connection pooling and "
            "request queuing prevent upstream saturation. Geographic routing directs "
            "users to the nearest regional cluster, reducing cross-region latency by "
            "40%. Rate limiting is applied per-client using a token bucket algorithm "
            "to prevent individual actors from monopolizing shared resources."
        ),
    },
    {
        "chunk_id": "chunk_caching",
        "text": (
            "Response caching operates at multiple tiers to optimize throughput and "
            "reduce backend load. An L1 in-memory cache stores frequently accessed "
            "query results with a 60-second TTL, achieving a 92% cache hit rate for "
            "read-heavy workloads. The L2 distributed cache handles session state and "
            "computed aggregations with configurable eviction policies. Cache "
            "invalidation follows a publish-subscribe pattern where write operations "
            "broadcast invalidation events to all cache nodes within 100ms. This "
            "multi-tier caching strategy reduces database query volume by 85% during "
            "peak demand, directly improving response latency from 180ms to 12ms."
        ),
    },
    {
        "chunk_id": "chunk_circuit_breaker",
        "text": (
            "Circuit breakers protect the system from cascading failures when "
            "downstream dependencies become unavailable. The implementation follows "
            "the three-state model: CLOSED (normal operation), OPEN (requests fail "
            "fast with ERR_CONN_RESET or HTTP 503), and HALF-OPEN (limited probe "
            "requests test recovery). Thresholds are configured per-service: 5 "
            "consecutive failures or a 50% error rate within a 30-second window "
            "triggers the circuit to open. When open, the system returns degraded "
            "responses from a fallback cache rather than propagating failures upstream."
        ),
    },
    {
        "chunk_id": "chunk_fault_tolerance",
        "text": (
            "Fault tolerance is achieved through redundancy at every layer of the "
            "architecture. Database replication uses a primary-replica topology with "
            "synchronous replication to at least one replica for durability guarantees. "
            "The system maintains an RPO of zero for critical transactions and an RTO "
            "of under 60 seconds through automated failover. Graceful degradation "
            "strategies ensure that non-critical features are disabled before core "
            "functionality is impacted. Health monitoring continuously validates "
            "service dependencies, and automated runbooks execute predefined recovery "
            "procedures when failure patterns are detected."
        ),
    },
    {
        "chunk_id": "chunk_retry_logic",
        "text": (
            "Transient failure handling employs exponential backoff with jitter to "
            "prevent thundering herd effects during partial outages. The retry policy "
            "is configured with a maximum of 3 attempts, initial delay of 100ms, and "
            "a backoff multiplier of 2.0. Idempotency keys are attached to all write "
            "operations to ensure safe retries without duplicate side effects. The "
            "system distinguishes between retryable errors (HTTP 429, 502, 503) and "
            "permanent failures (HTTP 400, 404) to avoid wasting resources on "
            "unrecoverable requests. Dead letter queues capture exhausted retries."
        ),
    },
    {
        "chunk_id": "chunk_encryption",
        "text": (
            "Data protection employs AES-256-GCM encryption for data at rest and "
            "TLS 1.3 for all data in transit. Database columns containing PII are "
            "encrypted using envelope encryption with customer-managed keys stored "
            "in a Hardware Security Module (HSM). API communication between internal "
            "microservices uses mutual TLS (mTLS) with automatic certificate rotation "
            "every 24 hours. The /api/v1/orders endpoint and all payment-related "
            "routes enforce additional field-level encryption for sensitive financial "
            "data. Encryption keys are versioned and rotated quarterly."
        ),
    },
    {
        "chunk_id": "chunk_access_control",
        "text": (
            "Authentication uses OAuth 2.0 with PKCE flow for public clients and "
            "client credentials grant for service-to-service communication. JWT "
            "tokens include scoped permissions and are validated against a centralized "
            "authorization service with sub-millisecond latency. Role-based access "
            "control (RBAC) enforces least-privilege principles with predefined roles "
            "for operators, developers, and auditors. API gateway policies enforce "
            "request signing and IP allowlisting for administrative endpoints. All "
            "authentication events are logged with correlation IDs for audit trails "
            "and compliance reporting under SOC 2 Type II requirements."
        ),
    },
    {
        "chunk_id": "chunk_key_management",
        "text": (
            "Cryptographic key lifecycle management follows NIST SP 800-57 guidelines. "
            "Master keys are generated and stored exclusively within FIPS 140-2 Level 3 "
            "certified HSMs. Data encryption keys (DEKs) are derived using HKDF-SHA256 "
            "and wrapped with key encryption keys (KEKs) before storage. Key rotation "
            "occurs automatically every 90 days, with emergency rotation capabilities "
            "that complete within 15 minutes. Access to key management operations "
            "requires multi-party authorization. Key usage is audited and anomaly "
            "detection flags unusual decryption patterns."
        ),
    },
    {
        "chunk_id": "chunk_observability",
        "text": (
            "The observability stack provides comprehensive visibility into system "
            "behavior through structured logging, distributed tracing, and metrics "
            "collection. Traffic patterns are analyzed in real-time to detect anomalies "
            "such as sudden load spikes, elevated error rates, or latency degradation. "
            "Scaling metrics including CPU utilization, memory pressure, and request "
            "queue depth feed into automated alerting pipelines. Load monitoring "
            "dashboards visualize request distribution across services and identify "
            "bottlenecks before they impact SLA compliance."
        ),
    },
    {
        "chunk_id": "chunk_deployment_rollback",
        "text": (
            "Deployment follows a blue-green strategy with automated canary analysis. "
            "New releases are rolled out to 5% of traffic initially, with automated "
            "rollback triggered if error rates exceed baseline by more than 2 standard "
            "deviations. Full rollout completes within 15 minutes for stateless "
            "services. Rollback procedures restore the previous version within 30 "
            "seconds using pre-built container images. Feature flags control the "
            "exposure of new functionality independently from deployment, allowing "
            "instant rollback of specific features without full redeployment."
        ),
    },
    {
        "chunk_id": "chunk_kafka_messaging",
        "text": (
            "Event-driven communication between services uses a distributed message "
            "broker with partitioned topics for parallelism. Consumer groups ensure "
            "exactly-once processing semantics through transactional offset commits. "
            "Failed message processing triggers automatic retries with configurable "
            "backoff policies before routing to dead letter topics. Message schemas "
            "are enforced through a centralized schema registry with backward "
            "compatibility validation. The messaging layer handles over 500,000 "
            "events per second with sub-10ms end-to-end latency."
        ),
    },
    {
        "chunk_id": "chunk_api_gateway",
        "text": (
            "The API gateway serves as the single entry point for all external "
            "requests to the /api/v1/ namespace. Request throttling limits each "
            "client to 1,000 requests per minute with configurable burst allowances. "
            "Authentication tokens are validated at the gateway layer before requests "
            "reach downstream services, reducing unauthorized traffic by 99.7%. "
            "Request transformation and response aggregation allow the gateway to "
            "compose responses from multiple microservices into unified API responses. "
            "Circuit breaker integration prevents gateway-level cascading failures."
        ),
    },
    {
        "chunk_id": "chunk_feature_flags",
        "text": (
            "Feature flag management enables controlled rollout of new functionality "
            "without requiring code deployments. Flags support percentage-based "
            "rollouts, user segment targeting, and A/B testing configurations. The "
            "evaluation engine processes flag decisions in under 1ms with local "
            "caching of flag definitions. Kill switches provide instant deactivation "
            "of problematic features across all service instances within 5 seconds. "
            "Flag lifecycle management enforces cleanup of stale flags through "
            "automated expiration policies and usage tracking."
        ),
    },
    {
        "chunk_id": "chunk_latency_optimization",
        "text": (
            "Inference latency optimization employs multiple strategies to maintain "
            "sub-100ms response times for AI-powered endpoints. Model quantization "
            "reduces serving overhead by 40% with negligible accuracy impact. Request "
            "batching groups concurrent inference requests to maximize GPU utilization. "
            "Edge caching of frequently requested predictions eliminates redundant "
            "model invocations. Connection pooling to model serving infrastructure "
            "reduces cold-start overhead from 2 seconds to under 50ms. Predictive "
            "pre-computation generates results for anticipated queries during low "
            "traffic periods."
        ),
    },
]
