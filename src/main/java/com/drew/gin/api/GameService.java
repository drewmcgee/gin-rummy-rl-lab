package com.drew.gin.api;

import com.drew.gin.core.game.Card;
import com.drew.gin.core.dto.ActionDto;
import com.drew.gin.core.dto.GameView;
import com.drew.gin.core.dto.CardDto;
import com.drew.gin.core.game.*;

import org.springframework.stereotype.Service;

import java.util.*;
import java.util.concurrent.ConcurrentHashMap;

@Service
public class GameService {

    private static final class Session {
        final String id;
        final long seed;
        final GinEngine engine;
        final GameState state;

        Session(String id, long seed, GinEngine engine, GameState state) {
            this.id = id;
            this.seed = seed;
            this.engine = engine;
            this.state = state;
        }
    }

    private final Map<String, Session> games = new ConcurrentHashMap<>();

    public GameView newGame(Long seedOpt, boolean debug) {
        long seed = (seedOpt != null) ? seedOpt : new Random().nextLong();
        String id = UUID.randomUUID().toString();

        GinEngine engine = new GinEngine(seed, GinRules.standard());
        GameState state = engine.reset();

        Session session = new Session(id, seed, engine, state);
        games.put(id, session);

        return toView(session, debug);
    }

    public GameView get(String id, boolean debug) {
        return toView(require(id), debug);
    }

    public GameView step(String id, ActionDto action, boolean debug) {
        Session s = require(id);
        s.engine.step(s.state, fromDto(action));
        return toView(s, debug);
    }

    private Session require(String id) {
        Session s = games.get(id);
        if (s == null) throw new NoSuchElementException("Unknown gameId: " + id);
        return s;
    }

    private static Action fromDto(ActionDto dto) {
        ActionType t = ActionType.valueOf(dto.type());
        return switch (t) {
            case DRAW_STOCK -> Action.drawStock();
            case DRAW_DISCARD -> Action.drawDiscard();
            case DISCARD -> Action.discard(requireCardId(dto));
            case KNOCK -> Action.knock(requireCardId(dto));
            case GIN -> Action.gin(requireCardId(dto));
        };
    }

    private static int requireCardId(ActionDto dto) {
        if (dto.cardId() == null) throw new IllegalArgumentException("cardId required for " + dto.type());
        return dto.cardId();
    }

    private static ActionDto toDto(Action a) {
        return new ActionDto(a.type().name(), a.cardId());
    }

    private static String cardStr(int id) {
        return Card.toString(id);
    }

    private static CardDto cardDto(int id) {
        return new CardDto(id, Card.toString(id));
    }

    private GameView toView(Session sess, boolean debug) {
        GameState s = sess.state;

        // discardTop
        CardDto discardTop = s.discard.isEmpty() ? null : cardDto(s.discard.get(s.discard.size() - 1));

        // hands
        List<CardDto> hand0 = s.hand0.stream().map(GameService::cardDto).toList();
        List<CardDto> hand1 = s.hand1.stream().map(GameService::cardDto).toList();

        List<ActionDto> legal = sess.engine.legalActions(s).stream().map(GameService::toDto).toList();

        Map<String, Object> dbg = null;
        if (debug) {
            dbg = new LinkedHashMap<>();
            dbg.put("seed", sess.seed);
            dbg.put("discardPile", s.discard.stream().map(GameService::cardStr).toList());
            dbg.put("stockTop", s.stock.isEmpty() ? null : cardStr(s.stock.get(s.stock.size() - 1)));
        }

        return new GameView(
                sess.id,
                s.phase.name(),
                s.toAct.name(),
                s.done,
                s.rewardP0,
                s.terminalReason,
                s.stock.size(),
                discardTop,
                s.discard.size(),
                hand0,
                hand1,
                legal,
                dbg
        );
    }
}
