package com.drew.gin.core.game;

public record Action(ActionType type, Integer cardId) {
    public static Action drawStock() { return new Action(ActionType.DRAW_STOCK, null); }
    public static Action drawDiscard() { return new Action(ActionType.DRAW_DISCARD, null); }
    public static Action discard(int cardId) { return new Action(ActionType.DISCARD, cardId); }
    public static Action knock(int cardId) { return new Action(ActionType.KNOCK, cardId); }
    public static Action gin(int cardId) { return new Action(ActionType.GIN, cardId); }
}
