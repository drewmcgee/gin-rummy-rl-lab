package com.drew.gin.api;

import com.drew.gin.core.dto.ActionDto;
import com.drew.gin.core.dto.GameView;
import com.drew.gin.core.dto.NewGameRequest;
import com.drew.gin.core.dto.StepGameRequest;

import org.springframework.web.bind.annotation.*;

@RestController
@RequestMapping("/api/game")

public class GameController {

    private final GameService gameService;

    public GameController(GameService gameService) {
        this.gameService = gameService;
    }

    @PostMapping("/new")
    public GameView newGame(@RequestBody(required = false) NewGameRequest req) {
        Long seed = (req == null) ? null : req.seed();
        boolean debug = req != null && req.debug();
        return gameService.newGame(seed, debug);
    }

    @GetMapping("/{id}")
    public GameView get(@PathVariable String id, @RequestParam(defaultValue = "false") boolean debug) {
        return gameService.get(id, debug);
    }

    @PostMapping("/{id}/step")
    public GameView step(@PathVariable String id, @RequestBody StepGameRequest req) {
        ActionDto a = new ActionDto(req.type(), req.cardId());
        return gameService.step(id, a, req.debug());
    }

    @PostMapping("/{id}/step-with-bot")
    public GameView stepWithBot(@PathVariable String id, @RequestBody StepGameRequest req) {
        ActionDto a = new ActionDto(req.type(), req.cardId());
        return gameService.stepWithBot(id, a, req.debug());
    }
}
