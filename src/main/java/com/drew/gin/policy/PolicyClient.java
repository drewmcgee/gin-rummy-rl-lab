package com.drew.gin.policy;

import com.drew.gin.core.dto.PolicyRequest;
import com.drew.gin.core.dto.PolicyResponse;
import com.fasterxml.jackson.databind.ObjectMapper;
import org.springframework.beans.factory.annotation.Value;
import org.springframework.stereotype.Service;

import java.net.URI;
import java.net.http.HttpClient;
import java.net.http.HttpRequest;
import java.net.http.HttpResponse;
import java.time.Duration;

@Service
public class PolicyClient {

    private final ObjectMapper mapper;
    private final HttpClient httpClient;
    private final URI endpoint;
    private final Duration timeout;
    private final boolean enabled;

    public PolicyClient(
            ObjectMapper mapper,
            @Value("${gin.policy.endpoint:}") String endpointRaw,
            @Value("${gin.policy.timeoutMs:2000}") long timeoutMs
    ) {
        this.mapper = mapper;
        this.timeout = Duration.ofMillis(timeoutMs);
        this.httpClient = HttpClient.newBuilder()
                .connectTimeout(this.timeout)
                .build();
        if (endpointRaw == null || endpointRaw.isBlank()) {
            this.endpoint = null;
            this.enabled = false;
        } else {
            this.endpoint = URI.create(endpointRaw);
            this.enabled = true;
        }
    }

    public PolicyResponse act(PolicyRequest request) {
        if (!enabled) {
            return new PolicyResponse(null, null, "Policy endpoint not configured.");
        }

        try {
            String payload = mapper.writeValueAsString(request);
            HttpRequest httpRequest = HttpRequest.newBuilder(endpoint)
                    .timeout(timeout)
                    .header("Content-Type", "application/json")
                    .POST(HttpRequest.BodyPublishers.ofString(payload))
                    .build();

            HttpResponse<String> response = httpClient.send(httpRequest, HttpResponse.BodyHandlers.ofString());
            if (response.statusCode() < 200 || response.statusCode() >= 300) {
                return new PolicyResponse(null, null, "Policy HTTP " + response.statusCode() + ": " + response.body());
            }

            return mapper.readValue(response.body(), PolicyResponse.class);
        } catch (Exception e) {
            return new PolicyResponse(null, null, "Policy request failed: " + e.getMessage());
        }
    }
}
