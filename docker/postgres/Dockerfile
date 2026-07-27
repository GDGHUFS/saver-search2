FROM groonga/pgroonga:4.0.6-debian-17

RUN rm -f /etc/apt/sources.list.d/apache-arrow.sources \
    && apt-get update \
    && apt-get install -y --no-install-recommends postgresql-17-pgvector \
    && rm -rf /var/lib/apt/lists/*

COPY docker/postgres/bootstrap/restore-search-data.sh \
    /usr/local/bin/restore-search-data

RUN chmod 0755 /usr/local/bin/restore-search-data
