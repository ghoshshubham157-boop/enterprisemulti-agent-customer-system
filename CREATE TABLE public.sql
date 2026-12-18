CREATE TABLE public.orders (
	id text NOT NULL,
	customer text NULL,
	status text NULL,
	amount numeric(12, 2) NULL,
	delivered bool DEFAULT false NULL,
	refunded bool DEFAULT false NULL,
	CONSTRAINT orders_pkey PRIMARY KEY (id)
)