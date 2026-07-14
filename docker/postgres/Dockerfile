FROM groonga/pgroonga:4.0.6-debian-17

ADD https://packages.apache.org/artifactory/arrow/debian/apache-arrow-apt-source-latest-trixie.deb /tmp/apache-arrow-apt-source.deb

RUN apt-get install -y /tmp/apache-arrow-apt-source.deb \
    && rm /tmp/apache-arrow-apt-source.deb \
    && apt-get update \
    && apt-get install -y --no-install-recommends postgresql-17-pgvector \
    && rm -rf /var/lib/apt/lists/*
