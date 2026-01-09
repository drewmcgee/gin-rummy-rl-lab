package com.drew.gin.core.dto;

import java.util.List;

public record MinDeadwoodResponse(
        int minDeadwood,
        int totalDeadwood,
        int pointsMelded,
        List<List<String>> chosenMelds
) { }
