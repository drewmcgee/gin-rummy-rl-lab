package com.drew.gin.core.dto;

import java.util.List;

public record PolicyRequest(PolicyObservation observation, List<ActionDto> legalActions) {}
