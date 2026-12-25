"use client";

import { Star } from "lucide-react";
import { useAuth } from "@/components/auth/AuthProvider";
import { useFavorites } from "@/lib/memberPrefs";

/** ⭐ favourite pairs: a star for the open pair plus one-tap chips. Guests get the sign-up popup on the star. */
export function FavoritesBar({ symbol, onSelect }: { symbol: string; onSelect: (symbol: string) => void }) {
  const { user, openAuth } = useAuth();
  const [favs, toggle] = useFavorites();
  const isFav = !!user && favs.includes(symbol);
  return (
    <div className="flex flex-nowrap items-center gap-1 min-w-0 max-w-full overflow-x-auto no-scrollbar" data-testid="favorites-bar">
      <button
        type="button"
        data-testid="favorite-star"
        aria-pressed={isFav}
        onClick={() => (user ? toggle(symbol) : openAuth("register", "⭐ Favori pariteler ve anlık bildirimler üyelere açık"))}
        title={user ? (isFav ? "Favorilerden çıkar" : "Favorilere ekle") : "Favori eklemek için ücretsiz üye olun"}
        className={`h-6 w-6 shrink-0 rounded-md border inline-flex items-center justify-center ${
          isFav ? "border-gold/60 bg-gold/15 text-gold" : "border-hairline bg-canvas text-muted hover:text-gold"
        }`}
      >
        <Star className="w-3.5 h-3.5" fill={isFav ? "currentColor" : "none"} />
      </button>
      {user &&
        favs.map((s) => (
          <button
            key={s}
            type="button"
            data-testid={`favorite-chip-${s}`}
            onClick={() => onSelect(s)}
            className={`h-6 px-1.5 shrink-0 rounded-md border text-[10px] font-mono whitespace-nowrap ${
              s === symbol ? "border-gold/60 text-gold bg-gold/10" : "border-hairline bg-canvas text-muted hover:text-ink"
            }`}
          >
            {s.replace("/USDT", "")}
          </button>
        ))}
    </div>
  );
}
