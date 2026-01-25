package com.drew.gin.api;

import com.drew.gin.core.game.Card;
import com.drew.gin.core.dto.ActionDto;
import com.drew.gin.core.dto.GameView;
import com.drew.gin.core.dto.CardDto;
import com.drew.gin.core.dto.PolicyRequest;
import com.drew.gin.core.dto.PolicyResponse;
import com.drew.gin.core.game.*;
import com.drew.gin.policy.PolicyClient;
import com.drew.gin.policy.PolicyObservationMapper;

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
    private final PolicyClient policyClient;

    public GameService(PolicyClient policyClient) {
        this.policyClient = policyClient;
    }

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

    public GameView stepWithBot(String id, ActionDto action, boolean debug) {
        Session s = require(id);
        s.engine.step(s.state, fromDto(action));

        List<ActionDto> botActions = new ArrayList<>();
        String botError = null;
        String botPolicy = null;

        while (!s.state.done && s.state.toAct == Player.P1) {
            List<ActionDto> legal = s.engine.legalActions(s.state).stream()
                    .map(GameService::toDto)
                    .toList();

            PolicyResponse resp = policyClient.act(new PolicyRequest(
                    PolicyObservationMapper.fromState(s.state, false),
                    legal
            ));

            if (resp.error() != null && !resp.error().isBlank()) {
                botError = resp.error();
                break;
            }
            if (resp.action() == null) {
                botError = "Policy returned no action.";
                break;
            }

            boolean legalChoice = legal.stream().anyMatch(a -> {
                if (!a.type().equals(resp.action().type())) return false;
                Integer left = a.cardId();
                Integer right = resp.action().cardId();
                int leftVal = left == null ? -1 : left;
                int rightVal = right == null ? -1 : right;
                return leftVal == rightVal;
            });
            if (!legalChoice) {
                botError = "Policy chose illegal action: " + resp.action().type() + " " + resp.action().cardId();
                break;
            }

            try {
                s.engine.step(s.state, fromDto(resp.action()));
            } catch (RuntimeException e) {
                botError = "Policy action failed: " + e.getMessage();
                break;
            }

            botActions.add(resp.action());
            if (resp.policyId() != null && !resp.policyId().isBlank()) {
                botPolicy = resp.policyId();
            }
        }

        return toView(
                s,
                debug,
                botActions.isEmpty() ? null : botActions,
                botError,
                botPolicy
        );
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
        return toView(sess, debug, null, null, null);
    }

    private GameView toView(Session sess, boolean debug, List<ActionDto> botActions, String botError, String botPolicy) {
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
                dbg,
                botActions,
                botError,
                botPolicy
        );
    }
}
