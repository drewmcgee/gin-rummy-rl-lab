package com.drew.gin.api;

import com.drew.gin.core.GinHandEvaluator;
import com.drew.gin.core.dto.MinDeadwoodRequest;
import com.drew.gin.core.dto.MinDeadwoodResponse;
import org.springframework.web.bind.annotation.*;

@RestController
@RequestMapping("/api/eval")
@CrossOrigin(origins = "http://localhost:5173")
public class EvalController {

    @PostMapping("/min-deadwood")
    public MinDeadwoodResponse minDeadwood(@RequestBody MinDeadwoodRequest req) {
        return GinHandEvaluator.minDeadwood(req);
    }
}
